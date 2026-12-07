"""
Bottle handoff through ROS 2: the same fixed-spot handoff as handoff_real, but
it commands the robot through Hello Robot's driver (stretch_core's
stretch_driver on the robot, stretch_simulation's driver in MuJoCo) using
hello_helpers' HelloNode, instead of talking to stretch_body directly.

    # robot, terminal 1: the driver, in position mode
    ros2 launch stretch_core stretch_driver.launch.py mode:=position
    # robot, terminal 2
    ros2 run water_bottle_robot handoff_ros --distance 0.70 --hand-top 0.83 --dry-run
    ros2 run water_bottle_robot handoff_ros --distance 0.70 --hand-top 0.83 --tug-threshold 8 --tug-sign 1
    # with the gripper camera lining it up (needs d405_basic.launch.py + gripper_bottle_detector)
    ros2 run water_bottle_robot handoff_ros --distance 0.70 --hand-top 0.83 --camera

Same options, safety stops and log as handoff_real (see docs/handoff_real_robot.md).
In sim (scripts/run_handoff_ros_sim.sh) only the dry run is meaningful: the sim
scene has no person or bottle, and the sim driver reports zero arm effort.

How commands go out: moves the state machine issues together (e.g. arm + lift)
are sent as ONE FollowJointTrajectory goal, because the driver runs one goal at
a time and rejects goals sent less than 0.2 s apart. Every joint gets an explicit
speed: a missing speed is sent as 0.0, which stretch_body passes to the wrist and
gripper motors, where it means "no speed limit".
"""
import argparse
import math
import sys
import threading
import time

from water_bottle_robot.manipulation.handoff_controller import RobotInterface
from water_bottle_robot.manipulation.robot_defaults import CLOSE_PCT, OPEN_PCT
from water_bottle_robot.manipulation.handoff_real import (
    LOG_COLUMNS, Abort, add_handoff_args, confirm, hand_over_if_holding, motion_timeout, new_log, plan_from_args,
    run)


class RosRobot(RobotInterface):
    """RobotInterface over stretch_driver's FollowJointTrajectory action and /stretch/joint_states."""

    dt = 0.05
    JOINTS = {"lift": "joint_lift", "arm": "wrist_extension", "wrist_yaw": "joint_wrist_yaw",
              "wrist_pitch": "joint_wrist_pitch", "wrist_roll": "joint_wrist_roll"}
    GRIPPER = "joint_gripper_finger_left"
    TOL = {"lift": 0.015, "arm": 0.01, "wrist_yaw": 0.05, "wrist_pitch": 0.05, "wrist_roll": 0.05}
    STILL = {"lift": 0.005, "arm": 0.005}   # m/s; wrist joints use 0.05 rad/s
    GOAL_RETRY_S = 3.0
    REPLY_TIMEOUT_S = 3.0      # driver not answering for this long = it's gone

    # "Open" asks for wider than any gripper opens; stretch_driver clips gripper goals to the
    # robot's own range (fail_out_of_range_goal is off by default), so this means fully open.
    # The textbook 50 pct opens our robot only part way: it reads ~290-330 pct fully open.
    OPEN_PCT = OPEN_PCT

    def __init__(self, node, spot, close_pct=CLOSE_PCT, holding_pct=None, tug_sign=1.0, log=None,
                 gripper_speed=None, open_pct=None):
        from hello_helpers.gripper_conversion import GripperConversion
        self.conv = conv = GripperConversion()
        # same pct units as the stretch_body version, converted to the driver's finger angle (rad)
        self.open_rad = conv.robotis_to_finger(self.OPEN_PCT if open_pct is None else open_pct)
        self.close_rad = conv.robotis_to_finger(close_pct)
        # None: no position check (closed = holding); see handoff_real --holding-pct
        self.holding_rad = None if holding_pct is None else conv.robotis_to_finger(holding_pct)
        self.node, self.spot, self.tug_sign, self.log = node, spot, tug_sign, log
        self.gripper_speed = gripper_speed
        self.pending = {}          # joint name -> (position, speed); sent as one goal
        self.targets = {}
        self.speeds = {}
        self.grip_cmd = None
        self.phase = ""
        self.runstopped = False
        self._lock = threading.Lock()
        self.base_future = None    # result of the last base goal (translate), None = no base motion
        # The driver reports a base goal done as soon as it has COMMANDED it (base joints have no
        # joint state), so base moves are tracked on odom: (kind, start pose, amount, t0, expected s)
        self.base_goal = None
        self._base_last = None     # (time, pose) for "has it stopped"
        self.results = []          # (goal, result future) of goals sent: the driver's verdict on each
        self.camera = None         # (seq, (x, y, z) in base_link, wall time) from /gripper_bottle/point
        self._cam_seq = 0

    # --- gripper camera (optional: --camera) ---
    CAMERA_MAX_AGE = 0.5   # s: older estimates count as "not seen"

    def enable_camera(self, topic="/gripper_bottle/point"):
        """Listen to gripper_bottle_detector. Its points are in the camera's frame; TF (from the
        driver's joint states + the robot's URDF) puts them in base_link."""
        from geometry_msgs.msg import PointStamped
        self.node.create_subscription(PointStamped, topic, self.on_bottle_point, 10)

    def on_bottle_point(self, msg):
        import rclpy.time
        from tf2_geometry_msgs import do_transform_point
        try:
            # latest transform: ALIGN only samples while the arm and base are still
            tf = self.node.tf2_buffer.lookup_transform("base_link", msg.header.frame_id, rclpy.time.Time())
        except Exception as e:   # no TF yet: skip this estimate
            self.node.get_logger().warn(f"no transform base_link <- {msg.header.frame_id}: {e}",
                                        throttle_duration_sec=2.0)
            return
        p = do_transform_point(msg, tf).point
        with self._lock:
            self._cam_seq += 1
            self.camera = (self._cam_seq, (p.x, p.y, p.z), time.time())

    def see_bottle(self):
        with self._lock:
            cam = self.camera
        if cam is None or time.time() - cam[2] > self.CAMERA_MAX_AGE:
            return None
        return cam[0], cam[1]

    def translate_base(self, dx, speed):
        """Drive the base straight dx m (stretch_driver's translate_mobile_base, position mode).
        Sent as its own goal; wait_motion waits for the driver to report it finished."""
        self.flush()
        handle = self._send({"translate_mobile_base": (float(dx), float(speed))})
        self.base_future = handle.get_result_async()
        self._start_base_goal("drive", dx, speed)

    def odom_pose(self):
        """(x, y, yaw) of base_link in odom, or None (driver not publishing odom)."""
        import rclpy.time
        try:
            tf = self.node.tf2_buffer.lookup_transform("odom", "base_link", rclpy.time.Time())
        except Exception:
            return None
        q = tf.transform.rotation
        return (tf.transform.translation.x, tf.transform.translation.y,
                math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))

    def _start_base_goal(self, kind, amount, speed):
        expected = abs(amount) / max(1e-3, abs(speed)) + 1.0
        self.base_goal = (kind, self.odom_pose(), float(amount), time.time(), expected)
        self._base_last = None

    BASE_TOL = {"drive": 0.015, "turn": math.radians(2.0)}

    def base_done(self):
        """Has the base reached its goal and stopped? On odom if there is one, else on time."""
        if self.base_goal is None:
            return True
        kind, start, amount, t0, expected = self.base_goal
        now = time.time()
        pose = self.odom_pose()
        if start is None or pose is None:
            done = now - t0 > expected * 1.5           # no odom: a conservative timer
        else:
            if kind == "drive":
                moved = (pose[0] - start[0]) * math.cos(start[2]) + (pose[1] - start[1]) * math.sin(start[2])
            else:
                moved = (pose[2] - start[2] + math.pi) % (2 * math.pi) - math.pi
            still = False
            if self._base_last is not None and now - self._base_last[0] > 0.2:
                lp = self._base_last[1]
                still = math.hypot(pose[0] - lp[0], pose[1] - lp[1]) < 0.002 and abs(pose[2] - lp[2]) < 0.003
                self._base_last = (now, pose)
            elif self._base_last is None:
                self._base_last = (now, pose)
            err = moved - amount
            if kind == "turn":       # compare wrapped: a 180 deg turn that overshoots reads as -179
                err = (err + math.pi) % (2 * math.pi) - math.pi
            done = still and (abs(err) < self.BASE_TOL[kind] or now - t0 > expected * 2)
        if done:
            self.base_goal = None
        return done

    # --- state (from /stretch/joint_states) ---
    def _js(self, name):
        js = self.node.joint_state
        try:
            i = list(js.name).index(name)
        except ValueError:
            raise Abort(f"joint '{name}' isn't in /stretch/joint_states (driver running? joints: {list(js.name)})")
        pos = js.position[i]
        vel = js.velocity[i] if len(js.velocity) > i else 0.0
        eff = js.effort[i] if len(js.effort) > i else 0.0
        return pos, vel, eff

    def has_joint(self, name):
        return name in self.node.joint_state.name

    def joint(self, name):
        return float(self._js(self.JOINTS[name])[0])

    def arm_effort(self):
        # stretch_driver publishes the arm motor's effort_pct as the effort of wrist_extension
        return self.tug_sign * float(self._js("wrist_extension")[2])

    def finger(self):
        return float(self._js(self.GRIPPER)[0])

    def gripper_pct(self):
        return float(self.conv.finger_to_robotis(self.finger()))

    @property
    def senses_holding(self):
        return self.holding_rad is not None

    def gripper_holding(self):
        if self.holding_rad is None:
            return self.grip_cmd == "closed"
        return self.grip_cmd == "closed" and self.finger() > self.holding_rad

    def estimate_bottle(self):
        return dict(self.spot)

    def check_safety(self):
        if self.runstopped:
            raise Abort("run-stop pressed")

    # --- commands: collected, then sent as one goal when the state machine waits ---
    def move(self, joint, target, speed):
        name = self.JOINTS[joint]
        if not self.has_joint(name):
            return   # e.g. no wrist pitch/roll without the dex wrist
        self.pending[name] = (float(target), float(speed))
        self.targets[joint], self.speeds[joint] = target, speed

    def turn_base(self, angle, speed):
        if abs(angle) > math.radians(1.0):
            raise Abort(f"plan wants a {math.degrees(angle):.1f} deg base turn; base motion is disabled here")

    def set_gripper(self, opening):
        self.grip_cmd = opening
        self.pending[self.GRIPPER] = (self.open_rad if opening == "open" else self.close_rad, self.gripper_speed)

    def flush(self):
        if not self.pending:
            return
        pose = dict(self.pending)
        self.pending.clear()
        # A goal can't mix joints with and without speeds (a missing speed reaches the motors as
        # "no limit"), so the speed-less ones (the gripper, at the driver's default speed) go first,
        # as a goal of their own
        plain = {k: p for k, (p, v) in pose.items() if v is None}
        timed = {k: (p, v) for k, (p, v) in pose.items() if v is not None}
        if plain:
            self._send(plain)
            if timed:
                time.sleep(0.25)                                  # the driver rejects goals < 0.2 s apart
        if timed:
            self._send(timed)

    def _send(self, goal):
        """Send one goal, retrying while the driver rejects it. Returns the accepted goal handle."""
        t0 = time.time()
        while True:
            fut = self.node.move_to_pose(goal, blocking=False)
            sent = time.time()
            while fut is not None and not fut.done():
                if time.time() - sent > self.REPLY_TIMEOUT_S:
                    raise Abort(f"the driver didn't answer the goal {goal} (still running?)")
                time.sleep(0.01)
            handle = fut.result() if fut is not None else None
            if handle is not None and handle.accepted:
                self.results.append((goal, handle.get_result_async()))
                return handle
            if time.time() - t0 > self.GOAL_RETRY_S:
                raise Abort(f"driver rejected the goal {goal} (is it in position mode?)")
            time.sleep(0.25)   # the driver rejects goals < 0.2 s after the previous one

    def halt(self):
        self.pending.clear()

        def stop():
            try:
                self.node.stop_the_robot()
            except Exception as e:
                print("halt:", e)
        # stop_the_robot waits for the driver's reply forever: don't hang on a dead driver
        th = threading.Thread(target=stop, daemon=True)
        th.start()
        th.join(self.REPLY_TIMEOUT_S)
        if th.is_alive():
            print("halt: the driver didn't confirm the stop. USE THE RUN-STOP BUTTON.")

    # --- waiting ---
    def check_results(self):
        """Raise if the driver aborted a goal it had accepted (it then just doesn't move, so
        without this all you'd see is a timeout). The reason is in its error_string."""
        pending = []
        for goal, fut in self.results:
            if not fut.done():
                pending.append((goal, fut))
                continue
            res = fut.result()
            r = getattr(res, "result", None)
            code = getattr(r, "error_code", 0)
            if code != 0:
                raise Abort(f"the driver refused the move {goal}: {getattr(r, 'error_string', '') or code}")
        self.results = pending

    def motion_done(self):
        self.check_results()
        if self.base_future is not None:
            if not self.base_future.done():
                return False
            from action_msgs.msg import GoalStatus
            done, self.base_future = self.base_future.result(), None
            if done.status != GoalStatus.STATUS_SUCCEEDED:     # errors are caught by check_results above
                raise Abort("the base move was interrupted")
        if not self.base_done():
            return False
        for j, tgt in self.targets.items():
            pos, vel, _ = self._js(self.JOINTS[j])
            if abs(pos - tgt) > self.TOL[j] or abs(vel) > self.STILL.get(j, 0.05):
                return False
        return True

    def wait_motion(self, timeout=15.0):
        self.flush()
        timeout = motion_timeout(self, timeout)
        t0, ok = time.time(), 0
        while time.time() - t0 < timeout:
            ok = ok + 1 if self.motion_done() else 0
            if ok >= 4:
                return True
            yield
        now = {j: round(self.joint(j), 3) for j in self.targets}
        raise Abort(f"motion didn't finish in {timeout:.0f} s (targets {self.targets}, now {now}): "
                    "something is in the way or a joint is stuck")

    def wait_gripper(self, timeout=3.0):
        self.flush()
        # From the position: the driver's finger velocity is scaled so small (< 0.005 even at
        # full speed) that it can't tell moving from still.
        t0, still, last = time.time(), 0, self.finger()
        while time.time() - t0 < timeout:
            pos = self.finger()
            moving, last = abs(pos - last) > 0.002, pos   # rad per tick, ~0.5 pct
            still = still + 1 if (time.time() - t0 > 0.3 and not moving) else 0
            if still >= 5:
                return True
            yield
        return False

    def wait(self, seconds):
        self.flush()
        t0 = time.time()
        while time.time() - t0 < seconds:
            yield

    def sample(self, t):
        if self.log:
            self.log.writerow([f"{t:.2f}", self.phase, f"{self.joint('lift'):.4f}", f"{self.joint('arm'):.4f}",
                               f"{self.joint('wrist_yaw'):.3f}", f"{self.finger():.3f}",
                               f"{self._js('wrist_extension')[2]:.2f}"])


def shutdown_ros(node, wait=2.0):
    """Stop ROS before Python exits. HelloNode spins in a DAEMON thread: exiting while it's
    inside rclpy's C++ code ends in 'terminate called without an active exception' and an
    'Aborted' exit, which made successful runs look like crashes (seen on the robot)."""
    import rclpy
    try:
        rclpy.try_shutdown()            # makes the executor's spin() return
    except Exception:
        pass
    t = getattr(node, "new_thread", None)
    if t is not None:
        t.join(wait)


def make_node():
    import hello_helpers.hello_misc as hm
    from rclpy.signals import uninstall_signal_handlers
    from std_msgs.msg import Bool

    node = hm.HelloNode.quick_create("handoff_ros")   # starts rclpy, waits for the driver's action + services
    # rclpy's own Ctrl-C handler shuts ROS down at once, and then halt() can't reach the driver.
    # Without it Ctrl-C is a plain KeyboardInterrupt; main() stops the robot, then shuts ROS down.
    uninstall_signal_handlers()
    return node, Bool


def preflight(homed, camera, n_detectors):
    """Why the handoff can't start, or None. homed: /is_homed messages received so far."""
    if homed and not homed[-1]:
        # the driver accepts moves on an unhomed robot and then just doesn't make them
        return ("the robot isn't homed (driver's /is_homed is false). Home it, then try again:\n"
                "  ros2 service call /home_the_robot std_srvs/srv/Trigger    # MOVES the robot\n"
                "or stop the driver and run stretch_robot_home.py")
    if camera and n_detectors == 0:
        return ("--camera, but nothing publishes /gripper_bottle/point: start the gripper camera "
                "(ros2 launch stretch_core d405_basic.launch.py) and gripper_bottle_detector first")
    return None


def main(argv=None):
    from rclpy.utilities import remove_ros_args
    argv = remove_ros_args(sys.argv if argv is None else ["handoff_ros"] + list(argv))[1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_handoff_args(ap)
    ap.add_argument("--camera", action="store_true",
                    help="line up with the bottle using the gripper camera before grasping (needs "
                         "d405_basic.launch.py and gripper_bottle_detector running). The measured spot "
                         "then only has to be within a few cm")
    ap.add_argument("--gripper-speed", type=float, default=None,
                    help="gripper speed sent to the driver (default: the driver's own default)")
    args = ap.parse_args(argv)
    planned = plan_from_args(ap, args)
    if planned is None:
        return 2
    kin, lim, spot = planned

    import rclpy
    print("connecting to the driver (stretch_driver / sim) ...")
    node, Bool = make_node()
    log_path, log_file, log = new_log(LOG_COLUMNS[:5] + ["finger_rad", "arm_effort_pct"])
    rr = RosRobot(node, spot, args.close_pct, args.holding_pct, args.tug_sign, log, args.gripper_speed,
                  args.open_pct)

    def on_runstop(msg):
        rr.runstopped = bool(msg.data)
    node.create_subscription(Bool, "/is_runstopped", on_runstop, 1)
    homed = []
    node.create_subscription(Bool, "/is_homed", lambda m: homed.append(bool(m.data)), 1)
    if args.camera:
        rr.enable_camera()
    try:
        t0 = time.time()
        while not node.joint_state.name and time.time() - t0 < 10.0:
            time.sleep(0.1)
        if not node.joint_state.name:
            print("no /stretch/joint_states from the driver after 10 s")
            return 1
        time.sleep(0.5)   # let /is_runstopped arrive
        if rr.runstopped:
            print("run-stop is pressed: release it and try again.")
            return 1
        problem = preflight(homed, args.camera, node.count_publishers("/gripper_bottle/point"))
        if problem:
            print(problem)
            return 1
        node.switch_to_position_mode()
        if not args.yes and not confirm():
            return 0
        res = run(rr, kin, lim, args.dry_run, args.stow, align=args.camera)
        return 0 if res.ok else 3
    except Abort as e:
        print("\nABORTED:", e)
        rr.halt()
        return 4
    except KeyboardInterrupt:
        print("\nCtrl-C: stopping.")
        rr.halt()
        return 4
    finally:
        hand_over_if_holding(rr)
        log_file.close()
        print("log:", log_path)
        node.destroy_node()
        shutdown_ros(node)
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
