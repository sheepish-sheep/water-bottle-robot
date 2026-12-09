#!/usr/bin/env python3
"""
The whole water-bottle trip, one stage after another:

  1. remember where the robot starts (map pose, from AMCL). --init X,Y,YAW: tell AMCL the robot is
     there first (instead of '2D Pose Estimate' in RViz)
  2. PICKUP   find the bottle (on a table, or held out by a person) and grab it, ending in the
              travel pose                          -> pickup_ros --scenario table|handoff
  3. FOUNTAIN drive there with the bottle (Nav2 + our avoidance, then the finish step into the
              nook), stay --wait s (standing in for filling it), and drive back to the start
              (--stay: stop at the fountain instead, e.g. to hand the bottle over there)
                                                   -> go_to_fountain --no-stow --wait 5 --return-to ...
  4. GIVE     (--handover) hold the bottle out; let go when the person tugs -> pickup_ros --give

Before each stage that moves, you type 'go' (the pickup and the hand-over ask themselves; this asks
before the fountain drive; go_to_fountain asks again before driving back). --yes: runs straight through. If a stage
fails, the trip stops there. Ctrl+C stops the stage running and the trip.

Needs, on the robot, in two terminals:
    ros2 launch parcs_stretch_nav2 navigation.launch.py teleop_type:=keyboard        # driver, lidar, map, AMCL, Nav2, RViz
    ros2 launch water_bottle_robot pickup_robot.launch.py driver:=false lidar:=false # head + gripper cameras, bottle localizer
then '2D Pose Estimate' in RViz, the fountain recorded (go_to_fountain --add-here / --add-final), and:
    ros2 run water_bottle_robot fountain_trip --scenario table            # or handoff, + --handover, --yes
"""
import argparse
import math
import subprocess
import sys
import time

AMCL_DEFAULT_START = (19.0, 19.0)


def start_pose(timeout=15.0):
    """The robot's map pose (x, y, yaw) from TF, or None."""
    import rclpy
    from rclpy.node import Node
    from rclpy.time import Time
    from tf2_ros import Buffer, TransformListener
    rclpy.init()
    node = Node("fountain_trip")
    buf = Buffer()
    TransformListener(buf, node)
    pose, end = None, time.monotonic() + timeout
    while pose is None and time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.2)
        try:
            t = buf.lookup_transform("map", "base_link", Time())
        except Exception:
            continue
        q = t.transform.rotation
        pose = (t.transform.translation.x, t.transform.translation.y,
                math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
    node.destroy_node()
    rclpy.shutdown()
    return pose


def set_initial_pose(pose, timeout=20.0):
    """Tell AMCL the robot is at pose (map x, y, yaw), like '2D Pose Estimate' in RViz, and wait until
    its estimate is within 0.3 m and 15 deg of it. Returns True when it is."""
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy
    from geometry_msgs.msg import PoseWithCovarianceStamped
    x, y, yaw = pose
    rclpy.init()
    node = Node("fountain_trip_init")
    pub = node.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
    got = {}
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", lambda m: got.update(m=m), latched)
    msg = PoseWithCovarianceStamped()
    msg.header.frame_id = "map"
    msg.pose.pose.position.x, msg.pose.pose.position.y = x, y
    msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    cov = [0.0] * 36
    cov[0] = cov[7] = 0.05 ** 2 * 4          # (10 cm)^2: we know the spot well
    cov[35] = math.radians(5) ** 2 * 4       # (10 deg)^2
    msg.pose.covariance = cov
    end, ok, sent = time.monotonic() + timeout, False, 0.0
    while time.monotonic() < end and not ok:
        if time.monotonic() - sent > 2.0:     # resend until AMCL answers (it may not be subscribed yet)
            msg.header.stamp = node.get_clock().now().to_msg()
            pub.publish(msg)
            sent = time.monotonic()
            got.pop("m", None)
        rclpy.spin_once(node, timeout_sec=0.1)
        m = got.get("m")
        if m is not None:
            p, q = m.pose.pose.position, m.pose.pose.orientation
            myaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            dyaw = abs(math.atan2(math.sin(myaw - yaw), math.cos(myaw - yaw)))
            ok = math.hypot(p.x - x, p.y - y) < 0.3 and dyaw < math.radians(15)
    node.destroy_node()
    rclpy.shutdown()
    return ok


def commands(args, start):
    """The stages: (name, what moves, command)."""
    pick = ["ros2", "run", "water_bottle_robot", "pickup_ros", "--scenario", args.scenario,
            "--speed", str(args.speed)]
    if not args.loose_grasp:
        pick.append("--strict-grasp")               # don't drive to the fountain if the grasp is unconfirmed
    if args.scenario == "handoff":
        pick.append("--carry")                       # fold into the travel pose to drive with it
    if args.bottle:
        pick += ["--bottle", args.bottle]
    go = ["ros2", "run", "water_bottle_robot", "go_to_fountain", "--localize", "none", "--no-stow",
          "--max-v", str(args.max_v), "--finish", args.finish, "--wait", str(args.wait),
          "--controller", args.controller]
    if not args.stay:
        go.append("--return-to=" + ",".join(f"{v:.3f}" for v in start))   # '=': a negative x isn't read as an option
    give = ["ros2", "run", "water_bottle_robot", "pickup_ros", "--give",
            "--handover-timeout", str(args.handover_timeout)]
    if args.yes:
        pick.append("--yes")
        go.append("--yes")
        give.append("--yes")
    stages = [("PICKUP", "the head looks around, the base turns and drives a little, the arm reaches out", pick),
              ("FOUNTAIN", "drives to the fountain with the bottle, waits" +
               ("" if args.stay else ", drives back to the start"), go)]
    if args.handover:
        stages.append(("GIVE", "the arm holds the bottle out to the robot's RIGHT", give))
    return stages


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=["table", "handoff"], default="table",
                    help="table: the bottle stands on a table; handoff: a person holds it out")
    ap.add_argument("--handover", action="store_true", help="at the end, hand the bottle to the person")
    ap.add_argument("--handover-timeout", type=float, default=30.0, help="s to wait for someone to take it")
    ap.add_argument("--wait", type=float, default=5.0, help="s to stay at the fountain")
    ap.add_argument("--finish", choices=["map", "camera", "none"], default="map",
                    help="the last bit into the fountain nook: saved map spot, or corrected with the ArUco marker")
    ap.add_argument("--controller", choices=["reactive", "nav2"], default="reactive")
    ap.add_argument("--max-v", type=float, default=0.15, help="m/s driving with the bottle")
    ap.add_argument("--speed", type=float, default=1.0, help="pickup arm/lift speed fraction")
    ap.add_argument("--loose-grasp", action="store_true",
                    help="let the pickup go on even when it can't confirm the grasp (default: strict -- "
                         "an unconfirmed grasp is a miss, so the trip never drives off empty-handed)")
    ap.add_argument("--bottle", help="bottle file for the pickup (default: config/bottle.yaml)")
    ap.add_argument("--from", dest="start_stage", choices=["pickup", "fountain", "give"], default="pickup",
                    help="skip the stages before this one (e.g. the robot already holds the bottle)")
    ap.add_argument("--start", metavar="X,Y,YAW", help="the pose to return to (default: where the robot is now)")
    ap.add_argument("--init", metavar="X,Y,YAW",
                    help="the robot's pose on the map now (m, m, deg): set AMCL there before the trip, "
                         "instead of '2D Pose Estimate' in RViz")
    ap.add_argument("--stay", action="store_true",
                    help="stop at the fountain instead of driving back to the start (the hand-over is then there)")
    ap.add_argument("--yes", action="store_true", help="don't ask before each stage")
    ap.add_argument("--dry-run", action="store_true", help="print the stages' commands, run nothing")
    args = ap.parse_args()

    if args.init and not args.dry_run:
        try:
            ix, iy, iyaw = (float(v) for v in args.init.split(","))
        except ValueError:
            sys.exit(f"--init needs X,Y,YAW (map m, m, deg), not {args.init!r}")
        print(f"Setting the robot's map pose to ({ix:.2f}, {iy:.2f}) facing {iyaw:.0f} deg ...")
        if not set_initial_pose((ix, iy, math.radians(iyaw))):
            sys.exit("AMCL didn't take the pose (no /amcl_pose near it within 20 s). Is the navigation launch running?")
        time.sleep(1.0)                      # let the map -> odom transform catch up
        print("AMCL is localized there.")
    if args.start:
        start = tuple(float(v) for v in args.start.split(","))
    elif args.dry_run:
        start = (0.0, 0.0, 0.0)
        if args.init:
            ix, iy, iyaw = (float(v) for v in args.init.split(","))
            start = (ix, iy, math.radians(iyaw))
    else:
        start = start_pose()
        if start is None:
            sys.exit("No map -> base_link transform. Is the class navigation launch running, and the robot localized "
                     "('2D Pose Estimate' in RViz)?")
        if math.hypot(start[0] - AMCL_DEFAULT_START[0], start[1] - AMCL_DEFAULT_START[1]) < 0.2:
            print("WARNING: that's AMCL's built-in starting guess, not a pose you set. Set '2D Pose Estimate' in "
                  "RViz first unless the robot really is there.")
    print(f"start (the robot comes back here): ({start[0]:.2f}, {start[1]:.2f}) facing {math.degrees(start[2]):.0f} deg")

    stages = commands(args, start)
    names = [n for n, _, _ in stages]
    first = {"pickup": "PICKUP", "fountain": "FOUNTAIN", "give": "GIVE"}[args.start_stage]
    if first not in names:
        sys.exit(f"--from {args.start_stage}: that stage isn't in this trip (add --handover for give)")
    stages = stages[names.index(first):]
    for name, moves, cmd in stages:
        print(f"\n===== {name}: {moves}\n      {' '.join(cmd)}")
        if args.dry_run:
            continue
        asks_itself = name in ("PICKUP", "GIVE")          # pickup_ros asks 'go' itself unless --yes
        if not args.yes and not asks_itself and input(f"Type 'go' to start {name} (anything else stops the trip): ").strip().lower() != "go":
            sys.exit(f"Trip stopped before {name}.")
        t0 = time.monotonic()
        try:
            rc = subprocess.call(cmd)
        except KeyboardInterrupt:
            sys.exit(f"\nCtrl+C: trip stopped during {name}.")
        if rc != 0:
            sys.exit(f"{name} failed (exit code {rc}), trip stopped. Rerun from here with --from "
                     f"{name.lower()} --start {start[0]:.3f},{start[1]:.3f},{start[2]:.3f}")
        print(f"===== {name} done ({time.monotonic() - t0:.0f} s)")
    print("\nTRIP DONE")


if __name__ == "__main__":
    main()
