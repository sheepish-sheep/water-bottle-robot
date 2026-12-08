"""
Find and pick up a water bottle on the real Stretch (or the MuJoCo ROS sim), with
both cameras. Same task logic as the MuJoCo sim (pickup_task.py).

    # robot: driver (position mode, publishing odom), cameras, the localizer, then this
    ros2 launch stretch_core stretch_driver.launch.py mode:=position broadcast_odom_tf:=True
    ros2 launch stretch_core d435i_high_resolution.launch.py       # head camera 1280x720 (+ aligned depth)
    ros2 launch stretch_core d405_basic.launch.py                  # gripper camera
    ros2 run water_bottle_robot bottle_localizer --ros-args -p diameter:=0.047 \\
        -p head.detector:=aruco:10@0.05 -p gripper.detector:=aruco:10@0.05
    ros2 run water_bottle_robot pickup_ros --bottle-height 0.27            # asks before moving

Safety as in handoff_ros: it asks before moving, refuses when not homed or
run-stopped, stops on Ctrl-C / the run-stop / a driver error / a stuck motion.
The base only makes short local moves (a smooth curve of about a meter, driven by
velocity in the driver's navigation mode, or turn in place / drive straight < 1 m):
clear the area; long trips belong to Nav2 (navigation/). It goes back to position mode
after every curve, and on any stop. If no clear curve reaches the bottle (it's across a
table) and launch/local_nav.launch.py is running, Nav2 first drives it to a staging pose
(docs/navigation_stage.md); the Nav2 goal is cancelled on any stop.
"""
import argparse
import json
import math
import sys
import time

import numpy as np

from water_bottle_robot.manipulation.handoff_controller import Result
from water_bottle_robot.manipulation.handoff_real import Abort, new_log, step_task
from water_bottle_robot.manipulation.handoff_ros import RosRobot, make_node, preflight, shutdown_ros
from water_bottle_robot.manipulation.pickup_task import PickupConfig, give, pickup, release_open, release_stow
from water_bottle_robot.manipulation.robot_api import BottleView, PickupRobot
from water_bottle_robot.manipulation.robot_defaults import CLOSE_PCT, GRIPPER_HOLDING_PCT, TUG_FORCE, real_robot_limits


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class RosPickupRobot(RosRobot, PickupRobot):
    JOINTS = {**RosRobot.JOINTS, "head_pan": "joint_head_pan", "head_tilt": "joint_head_tilt"}
    TOL = {**RosRobot.TOL, "head_pan": 0.06, "head_tilt": 0.06}
    STILL = {**RosRobot.STILL, "head_pan": 0.2, "head_tilt": 0.2}     # rad/s: head velocity readings jitter
    HEAD = ("head_pan", "head_tilt")
    STATE_MAX_AGE = 0.5          # s: /bottle/state older than this = localizer not running

    def __init__(self, node, close_pct=CLOSE_PCT, holding_pct=None, log=None, gripper_speed=None, open_pct=None,
                 tug_sign=1.0):
        super().__init__(node, spot=None, close_pct=close_pct, holding_pct=holding_pct, tug_sign=tug_sign, log=log,
                         gripper_speed=gripper_speed, open_pct=open_pct)
        self.state, self.state_t = None, 0.0
        self.reset_client = None
        self.grid = None           # LocalMap from /bottle/obstacles
        self._hist = {}            # joint -> [(t, pos)], to tell if it's still (see _speed)
        self._map_high = None      # /bottle/obstacles_high, paired with the next /bottle/obstacles
        self._meas = {}            # camera -> [(t, frame, position)]: its own measurements (grasp check)
        self.driver_mode = None    # stretch_driver's /mode (position / navigation / runstopped ...)
        self._scan = None          # (receive time, LaserScan) from the base lidar

    # --- the localizer ---
    def enable_localizer(self):
        from std_msgs.msg import String
        from std_srvs.srv import Trigger
        from nav_msgs.msg import OccupancyGrid
        self.node.create_subscription(String, "/bottle/state", self.on_state, 10)
        self.node.create_subscription(String, "/mode", lambda m: setattr(self, "driver_mode", m.data), 1)
        self.node.create_subscription(OccupancyGrid, "/bottle/obstacles_high", self.on_map_high, 1)
        self.node.create_subscription(OccupancyGrid, "/bottle/obstacles", self.on_map, 1)
        self.reset_client = self.node.create_client(Trigger, "/bottle/reset")
        self.clear_map_client = self.node.create_client(Trigger, "/bottle/clear_map")

    # --- the base lidar (turn checks) ---
    SCAN_MAX_AGE = 0.5           # s: an older scan isn't used (the head's map is, instead)

    def enable_lidar(self, topic="/scan_filtered"):
        """stretch_core's rplidar.launch.py: /scan_filtered has the robot's own mast and body
        filtered out (stretch_core's laser_filter_params.yaml)."""
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import LaserScan
        self.node.create_subscription(LaserScan, topic, lambda m: setattr(self, "_scan", (time.time(), m)),
                                      qos_profile_sensor_data)

    def scan_points(self):
        """The latest lidar scan as odom (x, y) points (N x 2), or None if there's no fresh one."""
        sc = self._scan
        if sc is None or time.time() - sc[0] > self.SCAN_MAX_AGE:
            return None
        m = sc[1]
        r = np.asarray(m.ranges, float)
        a = m.angle_min + np.arange(len(r)) * m.angle_increment
        ok = np.isfinite(r) & (r > max(m.range_min, 0.05)) & (r < min(m.range_max, 3.0))
        try:
            tf = self._tf("odom", m.header.frame_id)
        except Exception:
            return None
        from water_bottle_robot.perception.bottle_localizer import quat_to_R
        q, tr = tf.transform.rotation, tf.transform.translation
        R = quat_to_R(q.x, q.y, q.z, q.w)
        p = np.stack([r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok]), np.zeros(int(ok.sum()))], 1)
        return (p @ R.T + np.array([tr.x, tr.y, tr.z]))[:, :2]

    def on_state(self, msg):
        st = json.loads(msg.data)
        with self._lock:
            self.state, self.state_t = st, time.time()
            # each camera's own latest measurement (fixed frame): keep the distinct ones
            for cam, info in (st.get("cameras") or {}).items():
                m = info.get("meas")
                if m is None:
                    continue
                buf = self._meas.setdefault(cam, [])
                if not buf or buf[-1][0] != m["t"]:
                    buf.append((m["t"], st.get("frame"), np.array(m["position"], float)))
                    del buf[:-60]

    def now(self):
        return time.time()

    def camera_points(self, camera, since):
        """The camera's own measurements after `since`, in the CURRENT base frame (the base holds
        still while they're used: the grasp check)."""
        with self._lock:
            buf = list(self._meas.get(camera, []))
        out = []
        for t, frame, z in buf:
            if t <= since:
                continue
            try:
                tf = self._tf("base_link", frame)
            except Exception:
                continue
            from water_bottle_robot.perception.bottle_localizer import quat_to_R
            q, tr = tf.transform.rotation, tf.transform.translation
            out.append(quat_to_R(q.x, q.y, q.z, q.w) @ z + np.array([tr.x, tr.y, tr.z]))
        return out

    def gripper_effort(self):
        try:
            return float(self._js(self.GRIPPER)[2])
        except Exception:
            return None

    def sample(self, t):
        if self.log:
            with self._lock:
                s = self.state or {}
            seen = bool(s.get("seen"))
            pos = s.get("position") if seen else None
            self.log.writerow([f"{t:.2f}", self.phase, f"{self.joint('lift'):.4f}", f"{self.joint('arm'):.4f}",
                               f"{self.joint('wrist_yaw'):.3f}", f"{self.finger():.3f}",
                               f"{self._js('wrist_extension')[2]:.2f}", f"{self._js(self.GRIPPER)[2]:.2f}",
                               f"{self.joint('head_pan'):.3f}", f"{self.joint('head_tilt'):.3f}",
                               int(seen), "+".join(sorted((s.get("sources") or {}).keys())) if seen else "",
                               *(f"{c:.3f}" for c in (pos or (float("nan"),) * 3)),
                               s.get("n", ""), s.get("generation", "")])

    def on_map_high(self, msg):
        with self._lock:
            self._map_high = msg

    def on_map(self, msg):
        from water_bottle_robot.perception.occupancy import map_from_msg
        with self._lock:
            high = self._map_high
        g = map_from_msg(msg, high)
        with self._lock:
            self.grid = g

    def obstacle_map(self):
        with self._lock:
            return self.grid

    def save_map(self, tag):
        """The obstacle map and the base pose, to the log directory (for looking at it afterwards:
        ros2 run water_bottle_robot show_map)."""
        import os
        from water_bottle_robot.manipulation.handoff_real import LOG_DIR
        g = self.obstacle_map()
        if g is None:
            return None
        path = os.path.join(LOG_DIR, time.strftime(f"map_%Y%m%d_%H%M%S_{tag}.npz"))
        try:
            scan = self.scan_points()
            np.savez_compressed(path, occupied=g.occupied(), occupied_high=g.occupied_high(),
                                origin=g.origin, res=g.res, pose=np.array(self.base_pose()),
                                scan=np.zeros((0, 2)) if scan is None else scan)
        except Exception as e:                   # diagnostics must never stop a run
            print("saving the map:", e)
            return None
        return path

    def send(self):
        self.flush()

    def clear_obstacle_map(self):
        from std_srvs.srv import Trigger
        cli = getattr(self, "clear_map_client", None)
        if cli is not None and cli.service_is_ready():
            cli.call_async(Trigger.Request())
            with self._lock:
                self.grid = None            # the old copy is stale; the localizer republishes every second

    def localizer_alive(self):
        return self.state is not None and time.time() - self.state_t < 2.0

    def _tf(self, target, source):
        import rclpy.time
        return self.node.tf2_buffer.lookup_transform(target, source, rclpy.time.Time())

    def bottle(self):
        with self._lock:
            s, t = self.state, self.state_t
        if s is None or not s.get("seen") or time.time() - t > self.STATE_MAX_AGE:
            return None
        try:
            tf = self._tf("base_link", s["frame"])
        except Exception:
            return None
        q, tr = tf.transform.rotation, tf.transform.translation
        from water_bottle_robot.perception.bottle_localizer import quat_to_R
        R = quat_to_R(q.x, q.y, q.z, q.w)
        p = R @ np.array(s["position"]) + np.array([tr.x, tr.y, tr.z])
        C = R @ np.array(s["cov"]) @ R.T
        age = s["age"] + (time.time() - t)
        return BottleView(p, C, age, {k: v + (time.time() - t) for k, v in s["sources"].items()},
                          s.get("n", 0), s.get("generation", 0))

    def forget_bottle(self):
        from std_srvs.srv import Trigger
        if self.reset_client is not None and self.reset_client.service_is_ready():
            self.reset_client.call_async(Trigger.Request())
        with self._lock:
            self.state = None

    # --- base ---
    def base_pose(self):
        p = self.odom_pose()
        if p is None:
            raise Abort("no odom -> base_link transform (start the driver with broadcast_odom_tf:=True)")
        return p

    def turn_base(self, angle, speed):
        """Rotate in place (stretch_driver's rotate_mobile_base, position mode), as its own goal."""
        if abs(angle) < math.radians(0.5):
            return
        self.flush()
        handle = self._send({"rotate_mobile_base": (float(angle), float(speed))})
        self.base_future = handle.get_result_async()
        self._start_base_goal("turn", angle, speed)

    # --- base, by velocity (smooth paths): the driver's navigation mode, Twist on /stretch/cmd_vel ---
    drives_velocity = True
    ODOM_MAX_AGE = 0.3           # s: stop if odom is older than this while driving by velocity
    _nav_mode = False
    _cmd_vel = None

    def odom_age(self):
        import rclpy.time
        try:
            tf = self.node.tf2_buffer.lookup_transform("odom", "base_link", rclpy.time.Time())
        except Exception:
            return float("inf")
        stamp = tf.header.stamp.sec + tf.header.stamp.nanosec * 1e-9
        return self.node.get_clock().now().nanoseconds * 1e-9 - stamp

    def _switch_mode(self, mode, timeout=3.0):
        """The driver's /switch_to_<mode>_mode, waiting at most `timeout` (HelloNode's own helpers
        wait forever). Raises Abort if it doesn't answer or refuses."""
        from std_srvs.srv import Trigger
        cli = getattr(self.node, f"switch_to_{mode}_mode_service")
        fut = cli.call_async(Trigger.Request())
        t0 = time.time()
        while not fut.done() and time.time() - t0 < timeout:
            time.sleep(0.02)
        if not fut.done() or fut.result() is None or not fut.result().success:
            raise Abort(f"the driver didn't switch to {mode} mode")
        # and it says so on /mode (yesterday's log had no "Changed to mode = navigation" at all)
        while self.driver_mode is not None and self.driver_mode != mode and time.time() - t0 < timeout:
            time.sleep(0.02)
        if self.driver_mode is not None and self.driver_mode != mode:
            raise Abort(f"the driver reports mode '{self.driver_mode}', not {mode}")

    def _twist(self, v, w):
        from geometry_msgs.msg import Twist
        if self._cmd_vel is None:
            self._cmd_vel = self.node.create_publisher(Twist, "/stretch/cmd_vel", 1)
        msg = Twist()
        msg.linear.x, msg.angular.z = float(v), float(w)
        self._cmd_vel.publish(msg)

    def drive_velocity(self, v, w):
        """One velocity command (the driver stops the base 0.5 s after the last one). Switches the
        driver to navigation mode on the first call; stop_base switches back."""
        if not self._nav_mode:
            self.flush()
            self._nav_mode = True              # (set first: a failed switch still gets switched back)
            self._switch_mode("navigation")
        age = self.odom_age()
        if age > self.ODOM_MAX_AGE:
            self.stop_base()
            raise Abort(f"odom is {age:.2f} s old while driving: stopped the base")
        self._twist(v, w)

    def stop_base(self):
        if self._cmd_vel is not None and self._nav_mode:     # (in position mode the driver rejects twists)
            for _ in range(3):
                self._twist(0.0, 0.0)
        if self._nav_mode:
            self._nav_mode = False
            self._switch_mode("position")

    # --- base, by Nav2 (navigation stage: around a table to where the curve can start) ---
    nav = None                   # navigation.nav2_client.Nav2Client, from enable_navigation

    def enable_navigation(self, action="/local_nav/navigate_to_pose", wait=3.0):
        """Use the Nav2 server from launch/local_nav.launch.py for navigate_to. Returns True if it's up."""
        from water_bottle_robot.navigation.nav2_client import Nav2Client
        self.nav = Nav2Client(self.node, action, frame="odom")
        return self.nav.wait_ready(wait)

    @property
    def navigates(self):
        return self.nav is not None and self.nav.client.server_is_ready()

    def navigate_to(self, x, y, yaw, xy_tol=0.15, yaw_tol=0.30, timeout=120.0):
        """Nav2 NavigateToPose in odom, the driver in navigation mode (Nav2's controller publishes
        /stretch/cmd_vel). Cancels the goal and goes back to position mode on the way out: done,
        timeout, stale odom, or the generator closed (Abort / Ctrl-C in the main loop: halt()
        cancels too). Nav2 only gets it near (local_nav.launch.py doesn't enforce the heading), then
        it turns in place to `yaw` by velocity. Returns (ok, reason); ok also needs the pose within
        ~2x the tolerances."""
        from water_bottle_robot.navigation.nav2_client import DONE
        self.flush()
        t0 = time.time()
        try:
            if not self._nav_mode:
                self._nav_mode = True
                self._switch_mode("navigation")
            self.nav.start(x, y, yaw)
            while self.nav.status() not in DONE:
                if time.time() - t0 > timeout:
                    return False, f"Nav2 didn't arrive in {timeout:.0f} s"
                age = self.odom_age()
                if age > 1.0:
                    raise Abort(f"odom is {age:.2f} s old while Nav2 drives: stopped the base")
                yield
            if self.nav.status() != "succeeded":
                return False, self.nav.reason()
            # local_nav doesn't enforce the heading (Humble's RPP spins short of the goal if it
            # does): turn in place here, by velocity (the staging pose has room for a full turn)
            if abs(math.remainder(yaw - self.base_pose()[2], 2 * math.pi)) > yaw_tol / 2:
                from water_bottle_robot.manipulation.base_path import PathAborted, _rotate_to
                try:
                    yield from _rotate_to(self, yaw, 0.4, yaw_tol / 2, 30.0)
                except PathAborted as e:
                    return False, str(e)
            px, py, pyaw = self.base_pose()
            dxy, dyaw = math.hypot(x - px, y - py), abs(math.remainder(yaw - pyaw, 2 * math.pi))
            if dxy > 2 * xy_tol or dyaw > 2 * yaw_tol:
                return False, f"Nav2 says arrived, but {dxy * 100:.0f} cm / {math.degrees(dyaw):.0f} deg off"
            return True, ""
        finally:
            self.nav.cancel()
            self.stop_base()

    def halt(self):
        if self.nav is not None:
            self.nav.cancel()
        try:
            self.stop_base()
        except Exception as e:
            print("halt: stopping the base:", e)
        super().halt()

    # --- head ---
    def look_at(self, point_base, speed=1.0):
        """Pan/tilt from the head's own frames in TF (so it's right whatever the calibration)."""
        try:
            pan_tf = self._tf("base_link", "link_head_pan")
            tilt_tf = self._tf("base_link", "link_head_tilt")
        except Exception:
            return
        p = np.asarray(point_base, float)
        a, b = pan_tf.transform.translation, tilt_tf.transform.translation
        pan = math.atan2(p[1] - a.y, p[0] - a.x)
        tilt = math.atan2(p[2] - b.z, math.hypot(p[0] - b.x, p[1] - b.y))
        lo, hi = -4.04, 1.73
        for cand in (pan, pan - 2 * math.pi, pan + 2 * math.pi):
            if lo <= cand <= hi:
                pan = cand
                break
        else:                                   # behind the head's dead zone: as far as it goes
            pan = min(max(pan, lo), hi)
        cur = self.joint("head_pan"), self.joint("head_tilt")
        if abs(pan - cur[0]) > 0.04 or abs(tilt - cur[1]) > 0.04:   # don't spam the driver with tiny moves
            self.move("head_pan", pan, speed)
            self.move("head_tilt", max(-1.5, min(0.7, tilt)), speed)
            # send it now: the task calls this while WAITING on other motions, and queued moves are
            # otherwise only sent when the next wait starts (the head would never get there)
            self.flush()

    def _speed(self, j):
        """How fast joint j is moving, from its POSITION over the last ~0.5 s: the reported
        velocities are noisy (the sim's lift reads +-1 cm/s while it sits still)."""
        name = self.JOINTS[j]
        pos, vel, _ = self._js(name)
        now = time.time()
        h = self._hist.setdefault(name, [])
        h.append((now, pos))
        while len(h) > 2 and now - h[0][0] > 0.5:
            h.pop(0)
        dt = h[-1][0] - h[0][0]
        return pos, (abs(h[-1][1] - h[0][1]) / dt if dt >= 0.3 else abs(vel))

    def _joint_problem(self, j, tgt):
        pos, speed = self._speed(j)
        bad = []
        if abs(pos - tgt) > self.TOL[j]:
            bad.append(f"at {pos:.3f}, target {tgt:.3f}")
        if speed > self.STILL.get(j, 0.05):
            bad.append(f"still moving {speed:.3f}/s")
        return ", ".join(bad)

    def _unfinished(self):
        return [j for j, tgt in self.targets.items() if self._joint_problem(j, tgt)]

    def motion_done(self):
        self.check_results()
        if self.base_future is not None:
            if not self.base_future.done():
                return False
            self.base_future = None
        if not self.base_done():
            return False
        return not self._unfinished()

    def wait_motion(self, timeout=15.0):
        """As RosRobot's, but a head that doesn't settle isn't a safety stop: the task just
        carries on (it logs a TIMEOUT). Anything else still aborts. The timeout grows to cover
        slow moves: folding the wrist 4 rad at --speed 0.5 takes 16 s on its own."""
        timeout = max(timeout, 1.5 * self._expected_duration() + 5.0)
        self._hist.clear()
        self.flush()
        t0, ok = time.time(), 0
        while time.time() - t0 < timeout:
            ok = ok + 1 if self.motion_done() else 0
            if ok >= 4:
                return True
            yield
        if self.base_done() and set(self._unfinished()) <= set(self.HEAD):
            return False
        why = [f"{j} {self._joint_problem(j, tgt)}" for j, tgt in self.targets.items() if self._joint_problem(j, tgt)]
        if self.base_future is not None and not self.base_future.done():
            why.append("the base goal hasn't returned")
        elif not self.base_done():
            why.append(f"the base hasn't reached its odom goal ({getattr(self, 'base_goal', None)})")
        raise Abort(f"motion didn't finish in {timeout:.0f} s: {'; '.join(why) or 'driver results pending'}. "
                    "Something is in the way or a joint is stuck")

    def _expected_duration(self):
        """Seconds the pending joint goals take at their commanded speeds (0 if none have one)."""
        t = 0.0
        for name, (target, speed) in self.pending.items():
            if speed and name != self.GRIPPER and self.has_joint(name):
                try:
                    t = max(t, abs(target - float(self._js(name)[0])) / speed)
                except Exception:
                    pass
        return t

    def lift_effort(self):
        return float(self._js("joint_lift")[2])


# stretch_driver aborts a position goal that isn't reached within default_goal_timeout_s (10 s):
# folding the wrist 4 rad at --speed 0.3 takes ~13 s ("Time to execute the current goal point
# exceeded the default_goal_timeout", seen on the robot). Our own wait_motion still catches a
# stuck joint (its timeout scales with the move).
DRIVER_GOAL_TIMEOUT = 60.0


def set_driver_goal_timeout(node, seconds, wait=3.0):
    """Raise the driver's per-goal timeout (it has a parameter callback for it). Best effort: the
    sim driver may not have the parameter."""
    from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
    from rcl_interfaces.srv import SetParameters
    cli = node.create_client(SetParameters, "/stretch_driver/set_parameters")
    if not cli.wait_for_service(timeout_sec=wait):
        print("note: couldn't reach /stretch_driver/set_parameters; its goal timeout stays at the default")
        return False
    req = SetParameters.Request()
    req.parameters = [Parameter(name="default_goal_timeout_s",
                                value=ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=float(seconds)))]
    fut = cli.call_async(req)
    t0 = time.time()
    while not fut.done() and time.time() - t0 < wait:
        time.sleep(0.05)
    ok = fut.done() and fut.result() is not None and all(r.successful for r in fut.result().results)
    print(f"driver goal timeout set to {seconds:.0f} s" if ok else
          "note: the driver didn't accept default_goal_timeout_s; long slow moves may be refused")
    return ok


def enable_self_collision(node, on=True, wait=3.0):
    """stretch_body's self-collision protection, through the driver's /self_collision_avoidance:
    it stops a joint before the gripper hits the lift's rail, the base or the head. A safety net
    under our own safe orderings (it doesn't plan around anything). Best effort."""
    from std_srvs.srv import SetBool
    cli = node.create_client(SetBool, "/self_collision_avoidance")
    if not cli.wait_for_service(timeout_sec=wait):
        print("note: the driver has no /self_collision_avoidance service: running without it")
        return False
    fut = cli.call_async(SetBool.Request(data=bool(on)))
    t0 = time.time()
    while not fut.done() and time.time() - t0 < wait:
        time.sleep(0.05)
    ok = fut.done() and fut.result() is not None and fut.result().success
    print(f"self-collision protection {'on' if on else 'off'}" if ok else
          "note: the driver didn't confirm /self_collision_avoidance")
    return ok


def release(robot, cfg, yes=False):
    """--release: open the gripper where it is; then, once the bottle is taken, stow the arm."""
    if not yes:
        print("\nThe gripper will OPEN where it is. Hold the bottle so it doesn't drop.")
        if input("Type 'go' to open: ").strip().lower() != "go":
            print("cancelled; nothing moved.")
            return 0
    res = Result()
    step_task(robot, release_open(robot, cfg, res), res)
    if not yes:
        print("\nTake the bottle. Next the arm STOWS: wrist straight, arm in, lift up, gripper closes.")
        if input("Type 'go' to stow (anything else leaves the arm where it is): ").strip().lower() != "go":
            print("gripper open, arm left where it is.")
            return 0
    res = Result()
    step_task(robot, release_stow(robot, cfg, res), res)
    print("\nRESULT:", "OK (released and stowed)" if res.ok else f"FAILED in {res.phase}: {res.reason}")
    return 0 if res.ok else 3


def give_cmd(robot, cfg, yes=False):
    """--give: hold out the bottle the robot is holding; let go when someone tugs on it."""
    if not yes:
        print("\nThe arm will reach out to the robot's RIGHT with the bottle. Take it with a gentle pull.")
        if input("Type 'go' to hold it out: ").strip().lower() != "go":
            print("cancelled; nothing moved.")
            return 0
    res = Result()
    step_task(robot, give(robot, cfg, res), res)
    print("\nRESULT:", "OK (handed over)" if res.ok else f"FAILED in {res.phase}: {res.reason}")
    return 0 if res.ok else 3


def main(argv=None):
    from rclpy.utilities import remove_ros_args
    argv = remove_ros_args(sys.argv if argv is None else ["pickup_ros"] + list(argv))[1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="table", choices=["table", "handoff"])
    ap.add_argument("--bottle", help="bottle file (config/bottle.yaml or a path): its height and grasp height. "
                    "Give the localizer the same file (-p bottle_file:=...)")
    ap.add_argument("--bottle-height", type=float, default=None, help="m, the bottle's total height (default 0.27, "
                    "or the bottle file's)")
    ap.add_argument("--hand-top", type=float, default=None,
                    help="handoff: m above the bottle's BOTTOM where the person's hand tops out")
    ap.add_argument("--speed", type=float, default=1.0, help="fraction of the default speeds")
    ap.add_argument("--no-self-collision", action="store_true",
                    help="don't turn on stretch_body's self-collision protection (on by default)")
    ap.add_argument("--close-pct", type=float, default=CLOSE_PCT,
                    help=f"gripper close target (stretch pct; 0 = fingertips touching, -100 = hardest squeeze). "
                         f"Default {CLOSE_PCT:g} (robot_defaults.py): lower squeezes harder, higher is gentler")
    ap.add_argument("--holding-pct", type=float, default=None,
                    help="gripper pct above which closed = holding. Default: none (checked with the cameras)")
    ap.add_argument("--no-drive", action="store_true", help="never drive the base, only turn in place")
    ap.add_argument("--nav-action", default="/local_nav/navigate_to_pose",
                    help="Nav2 NavigateToPose action for the navigation stage (launch/local_nav.launch.py). "
                         "Used when no clear curve reaches the bottle; without the server: turn-drive-turn")
    ap.add_argument("--no-nav", action="store_true", help="never use Nav2 for the navigation stage")
    ap.add_argument("--stop-after", choices=["search", "place", "reach"],
                    help="first tests: stop after finding the bottle / placing the base / reaching (no grasp)")
    ap.add_argument("--handover", action="store_true",
                    help="after the pickup, hold the bottle out to the robot's right and let go when someone "
                         "gives it a gentle pull (the handoff's tug detection)")
    ap.add_argument("--handover-timeout", type=float, default=PickupConfig.handover_timeout,
                    help="s to wait for someone to take it; then it keeps the bottle (default %(default)s)")
    ap.add_argument("--tug-threshold", type=float, default=TUG_FORCE,
                    help="smallest arm effort drop (effort_pct) that can count as a pull; the real threshold is "
                         "set from the measured noise (default %(default)s, as handoff_ros)")
    ap.add_argument("--tug-sign", type=float, default=1.0, choices=[1.0, -1.0],
                    help="+1 if pulling the gripper away from the robot makes arm effort go DOWN (as handoff_ros)")
    ap.add_argument("--release", action="store_true",
                    help="let go of the bottle: open the gripper (hold the bottle), then, once you've taken it, "
                         "stow the arm (travel pose). No search, no base motion")
    ap.add_argument("--give", action="store_true",
                    help="hand over the bottle it's holding: hold it out to the robot's right and let go on a "
                         "gentle pull (--handover-timeout). No search, no base motion")
    ap.add_argument("--carry", action="store_true",
                    help="--scenario handoff: still fold into the travel pose with the bottle afterwards "
                         "(to drive with it)")
    ap.add_argument("--strict-grasp", action="store_true",
                    help="if neither the cameras nor the gripper effort can confirm the grasp, treat it as a "
                         "MISS (retry, then abort) instead of going on as if held. Use for the full trip so "
                         "it never drives to the fountain empty-handed")
    ap.add_argument("--grasp-check", choices=["camera", "gripper"], default="camera",
                    help="how to tell the grasp worked. camera (default): the head watches the bottle rise. "
                         "gripper: only the finger position (closed above --holding-pct = holding, default "
                         f"{GRIPPER_HOLDING_PCT:g} with this)")
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args(argv)
    if args.release or args.give:
        args.no_nav = True
    if args.grasp_check == "gripper" and args.holding_pct is None:
        args.holding_pct = GRIPPER_HOLDING_PCT

    import dataclasses
    cfg = PickupConfig(scenario=args.scenario, hand_top_above_bottom=args.hand_top, stop_after=args.stop_after,
                       handover=args.handover, handover_timeout=args.handover_timeout, carry=args.carry,
                       grasp_if_unsure=not args.strict_grasp,
                       grasp_check_vision=args.grasp_check == "camera")
    if args.bottle:
        from water_bottle_robot import bottle_profile
        bottle = bottle_profile.load(args.bottle)
        cfg.bottle_height, cfg.grasp_frac = bottle.height, bottle.grasp / bottle.height
        print(bottle.summary())
        for s in bottle.problems():
            print("WARNING (bottle file):", s)
    if args.bottle_height is not None:
        cfg.bottle_height = args.bottle_height
    s = args.speed
    cfg.lim = dataclasses.replace(cfg.lim, lift_speed=cfg.lim.lift_speed * s, arm_speed=cfg.lim.arm_speed * s,
                                  arm_approach_speed=cfg.lim.arm_approach_speed * s,
                                  wrist_speed=cfg.lim.wrist_speed * s)
    cfg.lim = real_robot_limits(cfg.lim, args.tug_threshold)    # effort_pct tug detection, as the handoff
    cfg.drive_speed *= s
    cfg.turn_speed *= s
    if args.no_drive:
        cfg.reach_band = (cfg.lim.arm_reach_min, cfg.kin.arm_max - cfg.lim.arm_headroom)

    print("connecting to the driver ...")
    node, Bool = make_node()
    log_path, log_file, log = new_log(["t", "phase", "lift", "arm", "wrist_yaw", "finger_rad", "arm_effort_pct",
                                         "gripper_effort", "head_pan", "head_tilt", "bottle_seen", "bottle_by",
                                         "bottle_x_odom", "bottle_y_odom", "bottle_z", "bottle_n", "bottle_gen"])
    robot = RosPickupRobot(node, args.close_pct, args.holding_pct, log, tug_sign=args.tug_sign)
    if not (args.release or args.give):
        robot.enable_localizer()
        robot.enable_lidar()
    if not args.no_drive and not args.no_nav:
        up = robot.enable_navigation(args.nav_action)
        print(f"navigation stage: Nav2 at {args.nav_action}" if up else
              f"navigation stage off: no Nav2 at {args.nav_action} (start local_nav.launch.py to use it)")
    homed = []
    node.create_subscription(Bool, "/is_runstopped", lambda m: setattr(robot, "runstopped", bool(m.data)), 1)
    node.create_subscription(Bool, "/is_homed", lambda m: homed.append(bool(m.data)), 1)
    try:
        t0 = time.time()
        while (not node.joint_state.name or not (args.release or args.give or robot.localizer_alive())) \
                and time.time() - t0 < 10.0:
            time.sleep(0.1)
        if not node.joint_state.name:
            print("no /stretch/joint_states from the driver after 10 s")
            return 1
        if args.release or args.give:
            problem = preflight(homed, False, 1)
            if problem or robot.runstopped:
                print(problem or "run-stop is pressed: release it and try again")
                return 1
            node.switch_to_position_mode()
            set_driver_goal_timeout(node, DRIVER_GOAL_TIMEOUT)
            if not args.no_self_collision:
                enable_self_collision(node)
            return give_cmd(robot, cfg, args.yes) if args.give else release(robot, cfg, args.yes)
        if not robot.localizer_alive():
            print("no /bottle/state: start bottle_localizer first")
            return 1
        problem = preflight(homed, False, 1)
        if problem or robot.runstopped:
            print(problem or "run-stop is pressed")
            return 1
        try:
            robot.base_pose()
        except Exception:
            print("no odom -> base_link transform: start the driver with broadcast_odom_tf:=True")
            return 1
        print("lidar:", "ok (the search's turn checks use it)" if robot.scan_points() is not None else
              "no fresh /scan_filtered: turn checks use the head's map only (pickup_robot.launch.py starts "
              "the lidar; lidar:=false turns it off)")
        if robot.state.get("frame") != "odom":
            print(f"the localizer is tracking in '{robot.state.get('frame')}', not odom: restart it after the "
                  "driver is publishing odom (broadcast_odom_tf:=True)")
            return 1
        node.switch_to_position_mode()
        set_driver_goal_timeout(node, DRIVER_GOAL_TIMEOUT)
        if not args.no_self_collision:
            enable_self_collision(node)
        if not args.yes:
            print("\nThe robot will look around, TURN and DRIVE its base (short moves), raise the lift and")
            print("reach out to its right. Clear ~1.5 m around it; keep a hand on the run-stop.")
            if cfg.handover:
                print("Then it holds the bottle out to its RIGHT: take it with a gentle pull and it lets go.")
            if robot.navigates:
                print("If the bottle is across a table, Nav2 may drive it AROUND the table (a few meters).")
            if input("Type 'go' to start: ").strip().lower() != "go":
                print("cancelled; nothing moved.")
                return 0
        res = Result()
        step_task(robot, pickup(robot, cfg, res), res)
        print("\nRESULT:", "OK" if res.ok else f"FAILED in {res.phase}: {res.reason}")
        return 0 if res.ok else 3
    except Abort as e:
        print("\nABORTED:", e)
        robot.halt()
        return 4
    except KeyboardInterrupt:
        print("\nCtrl-C: stopping.")
        robot.halt()
        return 4
    finally:
        try:
            if robot.nav is not None:
                robot.nav.cancel()
            robot.stop_base()            # never leave the driver in navigation mode with a twist pending
        except Exception as e:
            print("stopping the base:", e)
        log_file.close()
        print("log:", log_path, flush=True)
        shutdown_ros(node)


if __name__ == "__main__":
    sys.exit(main())
