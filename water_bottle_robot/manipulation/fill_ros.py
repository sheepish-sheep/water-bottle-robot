"""
Run the fill task (manipulation/fill_task.fill) on the real Stretch at the fountain.

The robot must already be DOCKED: holding the bottle upright, parked parallel to the wall with the
arm side toward the fountain, the mouth roughly under the spout. go_to_fountain drives there and
the research doc's docking lines it up; this script is only the fill once docked. It reuses the
pickup's RosPickupRobot and step_task, so the same fill_task logic the unit tests run drives the
real arm here.

Staging (do these first -- docs/bottle_filling.md "Safety"):
  --present-only   PRESENT, hold a few seconds, RETRACT. No water. Watch the mouth reach the spout.
  --dry-run        PRESENT then RETRACT immediately. No wait, no water. Shortest motion check.
  --no-base        ADJUST searches with the arm only (no base jogs). Safer for the first runs.
A plain run (no --dry-run / --present-only) is a REAL fill: it waits for the bottle to get heavier.
Only do that with the instructor's OK, a person on the run-stop, and a towel down.

Calibrate --full-delta / --effort-sign once from the log this writes (lift_effort empty vs full at
the carry pose). Until then a real run's "full" is a guess; the timeout (--timeout) still caps it.

Usage (after a pickup has the bottle and the robot is docked):
  ros2 run water_bottle_robot fill_ros --present-only          # check the pose, no water
  ros2 run water_bottle_robot fill_ros --dry-run               # motion only
  ros2 run water_bottle_robot fill_ros --no-base --full-delta 8   # real fill, arm-only search
"""
import argparse
import sys
import time

from water_bottle_robot.manipulation.fill_task import FillConfig, fill
from water_bottle_robot.manipulation.handoff_controller import Result
from water_bottle_robot.manipulation.handoff_real import Abort, new_log, step_task
from water_bottle_robot.manipulation.handoff_ros import make_node, preflight, shutdown_ros
from water_bottle_robot.manipulation.pickup_ros import (DRIVER_GOAL_TIMEOUT, RosPickupRobot,
                                                        enable_self_collision, set_driver_goal_timeout)
from water_bottle_robot.manipulation.robot_defaults import CLOSE_PCT


def main(argv=None):
    from rclpy.utilities import remove_ros_args
    argv = remove_ros_args(sys.argv if argv is None else ["fill_ros"] + list(argv))[1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # staging / safety
    ap.add_argument("--dry-run", action="store_true",
                    help="PRESENT then RETRACT, no wait, no water -- a motion check")
    ap.add_argument("--present-only", action="store_true",
                    help="PRESENT, hold --present-hold s, RETRACT -- check the mouth reaches the spout, no fill")
    ap.add_argument("--present-hold", type=float, default=FillConfig.present_hold,
                    help="s to hold the presented pose in --present-only (default %(default)s)")
    ap.add_argument("--no-base", action="store_true",
                    help="ADJUST searches with the arm only, no base jogs (safer for the first runs)")
    ap.add_argument("--yes", action="store_true", help="don't ask before moving")
    # geometry (m), relative to the docked pose
    ap.add_argument("--rise", type=float, default=FillConfig.rise_to_spout,
                    help="m to raise the lift so the mouth comes up under the spout (default %(default)s)")
    ap.add_argument("--present-depth", type=float, default=FillConfig.present_depth,
                    help="m extra arm extension into the alcove (default %(default)s)")
    ap.add_argument("--carry-lift", type=float, default=FillConfig.carry_lift,
                    help="m lift height for the travel pose after RETRACT (default %(default)s)")
    # weighing the water
    ap.add_argument("--full-delta", type=float, default=FillConfig.full_delta,
                    help="lift-effort change from empty to a full bottle -- CALIBRATE from the log (default %(default)s)")
    ap.add_argument("--effort-sign", type=float, default=1.0, choices=[1.0, -1.0],
                    help="+1 if a FULLER bottle reads as LARGER lift_effort (check the log); flip if not")
    ap.add_argument("--stop-fraction", type=float, default=FillConfig.stop_fraction,
                    help="stop at this fraction of full, below the brim (default %(default)s)")
    ap.add_argument("--timeout", type=float, default=FillConfig.fill_timeout,
                    help="s hard cap on the fill (default %(default)s)")
    # misc, as pickup_ros
    ap.add_argument("--speed", type=float, default=1.0, help="fraction of the (already slow) fill speeds")
    ap.add_argument("--close-pct", type=float, default=CLOSE_PCT, help="gripper close target (as pickup_ros)")
    ap.add_argument("--holding-pct", type=float, default=None,
                    help="gripper pct above which closed = holding (default: none -> assume held)")
    ap.add_argument("--no-self-collision", action="store_true",
                    help="don't turn on stretch_body's self-collision protection (on by default)")
    args = ap.parse_args(argv)

    cfg = FillConfig(rise_to_spout=args.rise, present_depth=args.present_depth, carry_lift=args.carry_lift,
                     full_delta=args.full_delta, effort_sign=args.effort_sign, stop_fraction=args.stop_fraction,
                     fill_timeout=args.timeout, dry_run=args.dry_run, present_only=args.present_only,
                     present_hold=args.present_hold, use_base=not args.no_base)
    s = args.speed
    cfg.lift_speed *= s
    cfg.arm_speed *= s
    cfg.present_speed *= s
    cfg.base_speed *= s

    print("connecting to the driver ...")
    node, Bool = make_node()
    log_path, log_file, log = new_log(["t", "phase", "lift", "arm", "wrist_yaw", "finger_rad",
                                       "lift_effort", "arm_effort_pct", "gripper_effort", "holding", "stream"])
    # log=None: RosPickupRobot.sample is a no-op; we install our own fill sampler below
    robot = RosPickupRobot(node, args.close_pct, args.holding_pct, None)
    homed = []
    node.create_subscription(Bool, "/is_runstopped", lambda m: setattr(robot, "runstopped", bool(m.data)), 1)
    node.create_subscription(Bool, "/is_homed", lambda m: homed.append(bool(m.data)), 1)

    t0 = time.time()

    def sample_fill(t):
        """Log the fill signals every control tick (step_task calls robot.sample(t))."""
        try:
            eff = robot.gripper_effort()
            stream = {True: "1", False: "0", None: ""}[robot.stream_visible()]
            log.writerow([f"{t:.2f}", robot.phase, f"{robot.joint('lift'):.4f}", f"{robot.joint('arm'):.4f}",
                          f"{robot.joint('wrist_yaw'):.3f}", f"{robot.finger():.3f}", f"{robot.lift_effort():.2f}",
                          f"{robot._js('wrist_extension')[2]:.2f}", (f"{eff:.2f}" if eff is not None else ""),
                          int(robot.gripper_holding()), stream])
        except Exception:
            pass
    robot.sample = sample_fill

    try:
        while not node.joint_state.name and time.time() - t0 < 10.0:
            time.sleep(0.1)
        if not node.joint_state.name:
            print("no /stretch/joint_states from the driver after 10 s")
            return 1
        problem = preflight(homed, False, 0)
        if problem or robot.runstopped:
            print(problem or "run-stop is pressed: release it and try again")
            return 1
        try:
            robot.base_pose()
        except Exception:
            print("no odom -> base_link transform: start the driver with broadcast_odom_tf:=True")
            return 1
        if getattr(robot, "senses_holding", True) and not robot.gripper_holding():
            print("the gripper isn't holding a bottle (it isn't closed). Grab the bottle first "
                  "(pickup_ros) and dock at the fountain, then run this.")
            return 1

        node.switch_to_position_mode()
        set_driver_goal_timeout(node, DRIVER_GOAL_TIMEOUT)
        if not args.no_self_collision:
            enable_self_collision(node)

        if not args.yes:
            print("\nThe robot will RAISE the lift and EXTEND the arm to put the bottle mouth under the spout,")
            print(f"then {'hold briefly and back out' if cfg.present_only else 'back out'}. "
                  f"{'' if cfg.use_base else 'Arm-only search. '}Keep a hand on the run-stop; clear the arm's path.")
            if not (cfg.dry_run or cfg.present_only):
                print("** This is a REAL fill: it waits for the bottle to get heavier under running water.")
                print("** Only with the instructor's OK, a person on the run-stop, and a towel down.")
            if input("Type 'go' to start: ").strip().lower() != "go":
                print("cancelled; nothing moved.")
                return 0

        res = Result()
        step_task(robot, fill(robot, cfg, res), res)
        print("\nRESULT:", "OK" if res.ok else f"FAILED in {res.phase}", "-", res.reason)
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
            robot.stop_base()
        except Exception as e:
            print("stopping the base:", e)
        log_file.close()
        print("log:", log_path, flush=True)
        shutdown_ros(node)


if __name__ == "__main__":
    sys.exit(main())
