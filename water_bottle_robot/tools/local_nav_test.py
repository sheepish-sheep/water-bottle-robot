#!/usr/bin/env python3
"""
Pass/fail test of launch/local_nav.launch.py (the navigation stage) in the MuJoCo sim: one
NavigateToPose goal that has to go AROUND a table, with the table top only on our
/bottle/obstacles layer (the lidar sees just its legs). Normally run by
scripts/run_local_nav_sim.sh, which starts the sim, the localizer and local_nav.

    ros2 run water_bottle_robot local_nav_test --goal 2.4 0 180 --table 1.4,0,0.5,0.8 [--out PREFIX]

Points the head at the table, waits until the table is on /bottle/obstacles AND in Nav2's
global costmap, switches the driver to navigation mode, sends the goal and records odom,
the plans and the costmaps. PASS if Nav2 succeeds within --timeout, the robot ends within
--tol of the goal, and the base footprint (perception/occupancy.py FOOTPRINT) never overlaps
the table's top (--table cx,cy,sx,sy in odom, axis-aligned). Writes PREFIX.json,
PREFIX_before.png (costmap + our layer before driving) and PREFIX.png (after, with the
plan and the driven trace). Exit code 0 = PASS. Sim only: refuses to run without /clock.
"""
import argparse
import json
import math
import os
import sys
import threading
import time

import numpy as np


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def grid_array(m):
    """OccupancyGrid -> (H x W int array, origin x, origin y, resolution)."""
    a = np.array(m.data, np.int16).reshape(m.info.height, m.info.width)
    return a, m.info.origin.position.x, m.info.origin.position.y, m.info.resolution


def footprint_hits_box(pose, box, step=0.02):
    """Does the base footprint at pose (x, y, yaw) overlap the axis-aligned box (cx, cy, sx, sy)?"""
    from water_bottle_robot.perception.occupancy import FOOTPRINT
    x0, x1, y0, y1 = FOOTPRINT
    bx, by = np.meshgrid(np.arange(x0, x1 + 1e-9, step), np.arange(y0, y1 + 1e-9, step))
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    wx, wy = x + c * bx - s * by, y + s * bx + c * by
    cx, cy, sx, sy = box
    return bool(np.any((np.abs(wx - cx) < sx / 2) & (np.abs(wy - cy) < sy / 2)))


def plot(path, costmap, layer, plans, trace, goal, box, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle
    from water_bottle_robot.perception.occupancy import FOOTPRINT
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    if costmap is not None:
        a, ox, oy, r = grid_array(costmap)
        img = np.where(a < 0, 0, a).astype(float)
        ax.imshow(img, origin="lower", cmap="Greys", vmin=0, vmax=110,
                  extent=(ox, ox + a.shape[1] * r, oy, oy + a.shape[0] * r))
    if layer is not None:
        a, ox, oy, r = grid_array(layer)
        rgba = np.zeros(a.shape + (4,))
        rgba[a >= 50] = (0.85, 0.1, 0.1, 0.75)
        ax.imshow(rgba, origin="lower", extent=(ox, ox + a.shape[1] * r, oy, oy + a.shape[0] * r))
    for i, p in enumerate(plans):
        if len(p):
            ax.plot(p[:, 0], p[:, 1], "-", color="tab:blue", lw=1.0, alpha=0.35 if i < len(plans) - 1 else 1.0,
                    label="Nav2 plan (first, last)" if i == len(plans) - 1 else None)
    if len(trace):
        t = np.array(trace)
        ax.plot(t[:, 0], t[:, 1], "-", color="tab:green", lw=2, label="driven (odom)")
        x0, x1, y0, y1 = FOOTPRINT
        for pose in (t[0], t[-1]):
            c, s = math.cos(pose[2]), math.sin(pose[2])
            corners = [(pose[0] + c * u - s * v, pose[1] + s * u + c * v) for u, v in
                       ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
            ax.add_patch(Polygon(corners, fill=False, ec="tab:green", lw=1.5))
    if box is not None:
        cx, cy, sx, sy = box
        ax.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, fill=False, ec="k", ls="--", lw=1.2,
                               label="table top (truth)"))
    gx, gy, gyaw = goal
    ax.arrow(gx, gy, 0.3 * math.cos(gyaw), 0.3 * math.sin(gyaw), width=0.02, color="tab:orange", label="goal")
    ax.plot([], [], "s", color=(0.85, 0.1, 0.1), label="/bottle/obstacles (our layer)")
    ax.plot([], [], "s", color="0.4", label="Nav2 global costmap")
    ax.set_xlim(-1.5, 3.5)
    ax.set_ylim(-2.5, 2.5)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("odom x (m)")
    ax.set_ylabel("odom y (m)")
    ax.set_title(title, fontsize=9)
    ax.legend(loc="lower left", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--goal", nargs=3, type=float, metavar=("X", "Y", "YAW_DEG"), required=True)
    ap.add_argument("--table", default="", help="cx,cy,sx,sy (odom, m): the table top, for the collision check")
    ap.add_argument("--action", default="/local_nav/navigate_to_pose")
    ap.add_argument("--timeout", type=float, default=150.0)
    ap.add_argument("--nav2-timeout", type=float, default=60.0, help="s to wait for the action server")
    ap.add_argument("--map-timeout", type=float, default=40.0, help="s to wait for the table on the costmap")
    ap.add_argument("--tol", type=float, default=0.20, help="m, max final distance to the goal")
    ap.add_argument("--yaw-tol", type=float, default=3.2, help="rad, max final heading error (default: not "
                    "checked: local_nav leaves the final turn to the caller)")
    ap.add_argument("--head-tilt", type=float, default=-0.55)
    ap.add_argument("--truth-map", action="store_true",
                    help="publish /bottle/obstacles ourselves, from the --table box (what a perfect head depth "
                         "camera would map). For the sim, whose head depth images are mostly NaN; don't run "
                         "the localizer's map at the same time (-p map.enabled:=false)")
    ap.add_argument("--out", default=os.path.expanduser("~/ros2_ws/artifacts/nav_staging/local_nav"))
    args = ap.parse_args()
    box = tuple(float(v) for v in args.table.split(",")) if args.table else None
    goal = (args.goal[0], args.goal[1], math.radians(args.goal[2]))

    import rclpy
    import rclpy.time
    from control_msgs.action import FollowJointTrajectory
    from nav_msgs.msg import OccupancyGrid, Odometry, Path
    from rclpy.action import ActionClient
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from rosgraph_msgs.msg import Clock
    from std_srvs.srv import Trigger
    from trajectory_msgs.msg import JointTrajectoryPoint

    from water_bottle_robot.navigation.nav2_client import DONE, Nav2Client

    rclpy.init()
    node = rclpy.create_node("local_nav_test")
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    st = {"odom": None, "trace": [], "layer": None, "global": None, "plans": [], "clock": False}
    lock = threading.Lock()
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)

    def on_odom(m):
        p = m.pose.pose
        with lock:
            st["odom"] = (p.position.x, p.position.y, yaw_of(p.orientation))

    def on_plan(m):
        pts = np.array([[q.pose.position.x, q.pose.position.y] for q in m.poses])
        with lock:
            if len(pts) and (not st["plans"] or len(st["plans"]) < 200):
                st["plans"].append(pts)

    import tf2_ros
    from geometry_msgs.msg import Twist
    tfbuf = tf2_ros.Buffer()
    tf2_ros.TransformListener(tfbuf, node)
    st["cmd"] = (0.0, 0.0)
    st["diag"] = []          # (t, odom topic pose, TF pose + its age, last cmd_vel): what Nav2 saw vs did
    node.create_subscription(Twist, "/stretch/cmd_vel", lambda m: st.__setitem__("cmd", (m.linear.x, m.angular.z)), 10)
    node.create_subscription(Clock, "/clock", lambda m: st.__setitem__("clock", True), 1)
    node.create_subscription(Odometry, "/odom", on_odom, 10)
    node.create_subscription(OccupancyGrid, "/bottle/obstacles", lambda m: st.__setitem__("layer", m), 1)
    ns = args.action.rsplit("/", 1)[0]
    node.create_subscription(OccupancyGrid, f"{ns}/global_costmap/costmap", lambda m: st.__setitem__("global", m),
                             latched)
    node.create_subscription(Path, f"{ns}/plan", on_plan, 10)
    nav = Nav2Client(node, args.action)
    if args.truth_map:
        if box is None:
            print("--truth-map needs --table")
            return 2
        from water_bottle_robot.perception.occupancy import LocalMap, map_to_msg
        truth = LocalMap(size=8.0)
        cx, cy, sx, sy = box
        xs, ys = np.meshgrid(np.arange(cx - sx / 2, cx + sx / 2 + 1e-9, 0.02), np.arange(cy - sy / 2, cy + sy / 2 + 1e-9, 0.02))
        truth.add_points(np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, 0.74)], 1))
        pub = node.create_publisher(OccupancyGrid, "/bottle/obstacles", 1)
        pub_high = node.create_publisher(OccupancyGrid, "/bottle/obstacles_high", 1)

        def publish_truth():
            stamp = node.get_clock().now().to_msg()
            pub_high.publish(map_to_msg(truth, "odom", stamp, high=True))
            pub.publish(map_to_msg(truth, "odom", stamp))
        node.create_timer(1.0, publish_truth)
    result = {"goal": goal, "table": box, "pass": False}

    def finish(code, why):
        result["why"] = why
        with lock:
            trace, plans = list(st["trace"]), list(st["plans"])
        result["trace"] = [list(map(float, p)) for p in trace]
        result["n_plans"] = len(plans)
        result["diag"] = st.get("diag", [])
        result["plan_ends"] = [[round(float(v), 3) for v in pl[-1]] + [len(pl)] for pl in plans[-5:]]
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out + ".json", "w") as f:
            json.dump(result, f, indent=1)
        if st["global"] is not None:          # for videos / later plots (tools/local_nav_video.py)
            g, ox, oy, r = grid_array(st["global"])
            np.savez_compressed(args.out + "_maps.npz", global_cost=g, global_origin=(ox, oy, r),
                                plans=np.array([pl for pl in plans], dtype=object), allow_pickle=True)
        shown = [plans[0], plans[-1]] if len(plans) > 1 else plans
        plot(args.out + ".png", st["global"], st["layer"], shown, trace, goal, box,
             f"local_nav: {'PASS' if result['pass'] else 'FAIL'}: {why}")
        print(("PASS: " if result["pass"] else "FAIL: ") + why)
        print("wrote", args.out + ".json", args.out + ".png")
        nav.cancel()
        ex.shutdown()
        rclpy.try_shutdown()
        return code

    try:
        t0 = time.time()
        while not st["clock"] and time.time() - t0 < 10:
            time.sleep(0.1)
        if not st["clock"]:
            print("no /clock: this test only runs against the sim")
            return 2
        if not nav.wait_ready(args.nav2_timeout):
            return finish(1, f"no Nav2 action server at {args.action} after {args.nav2_timeout:.0f} s")

        # head down at the table: the obstacle map is built from the head camera's depth
        fjt = ActionClient(node, FollowJointTrajectory, "/stretch_controller/follow_joint_trajectory")
        if fjt.wait_for_server(timeout_sec=10.0):
            g = FollowJointTrajectory.Goal()
            g.trajectory.joint_names = ["joint_head_pan", "joint_head_tilt"]
            pt = JointTrajectoryPoint()
            pt.positions = [0.0, args.head_tilt]
            g.trajectory.points = [pt]
            fjt.send_goal_async(g)
            time.sleep(3.0)

        # the table top must be on our layer and in Nav2's global costmap (the StaticLayer works)
        t0, ok = time.time(), False
        while time.time() - t0 < args.map_timeout:
            lay, glob = st["layer"], st["global"]
            if lay is not None and glob is not None and box is not None:
                a, ox, oy, r = grid_array(glob)
                cx, cy, sx, sy = box
                xs, ys = np.meshgrid(np.arange(cx - sx / 2 + 0.05, cx + sx / 2 - 0.05, 0.05),
                                     np.arange(cy - sy / 2 + 0.05, cy + sy / 2 - 0.05, 0.05))
                ii, jj = ((ys - oy) / r).astype(int), ((xs - ox) / r).astype(int)
                inside = (ii >= 0) & (ii < a.shape[0]) & (jj >= 0) & (jj < a.shape[1])
                frac = float(np.mean(a[ii[inside], jj[inside]] >= 99)) if inside.any() else 0.0
                result["table_lethal_frac_before"] = frac
                if frac > 0.6:
                    ok = True
                    break
            time.sleep(0.5)
        if st["global"] is not None:
            plot(args.out + "_before.png", st["global"], st["layer"], [], [], goal, box,
                 "before driving: Nav2 global costmap (grey) + /bottle/obstacles (red)")
        if not ok:
            return finish(1, f"the table never showed up as lethal in the global costmap "
                             f"({result.get('table_lethal_frac_before', 0):.0%} of its top)")

        cli = node.create_client(Trigger, "/switch_to_navigation_mode")
        if cli.wait_for_service(timeout_sec=5.0):
            fut = cli.call_async(Trigger.Request())
            t1 = time.time()
            while not fut.done() and time.time() - t1 < 5.0:
                time.sleep(0.05)

        with lock:
            st["plans"].clear()
        nav.start(*goal)
        t0, collided = time.time(), None
        while nav.status() not in DONE:
            if time.time() - t0 > args.timeout:
                nav.cancel()
                return finish(1, f"no arrival in {args.timeout:.0f} s")
            with lock:
                p = st["odom"]
                if p is not None:
                    st["trace"].append(p)
            try:
                tf = tfbuf.lookup_transform("odom", "base_link", rclpy.time.Time())
                stamp = tf.header.stamp.sec + tf.header.stamp.nanosec * 1e-9
                tfp = (tf.transform.translation.x, tf.transform.translation.y, yaw_of(tf.transform.rotation),
                       time.time() - stamp)
            except Exception:
                tfp = None
            st["diag"].append((round(time.time() - t0, 2), p, tfp, st["cmd"]))
            if p is not None and box is not None and collided is None and footprint_hits_box(p, box):
                collided = p
            time.sleep(0.1)
        dt = time.time() - t0
        p = st["odom"]
        err = math.hypot(goal[0] - p[0], goal[1] - p[1])
        err_yaw = abs(math.remainder(goal[2] - p[2], 2 * math.pi))
        with lock:
            plans = list(st["plans"])
        crossed = box is not None and any(np.any((np.abs(pl[:, 0] - box[0]) < box[2] / 2) &
                                                 (np.abs(pl[:, 1] - box[1]) < box[3] / 2)) for pl in plans)
        result.update(status=nav.status(), seconds=round(dt, 1), err=round(err, 3), err_yaw=round(err_yaw, 3),
                      final=list(p), collided=list(collided) if collided else None, plan_crossed_table=bool(crossed))
        problems = []
        if nav.status() != "succeeded":
            problems.append(f"Nav2 {nav.status()}")
        if err > args.tol or err_yaw > args.yaw_tol:
            problems.append(f"ended {err * 100:.0f} cm / {math.degrees(err_yaw):.0f} deg from the goal")
        if collided:
            problems.append(f"footprint overlapped the table at ({collided[0]:.2f}, {collided[1]:.2f})")
        result["pass"] = not problems
        return finish(0 if not problems else 1, "; ".join(problems) or
                      f"arrived in {dt:.0f} s, {err * 100:.0f} cm / {math.degrees(err_yaw):.0f} deg off, "
                      f"never touched the table")
    except KeyboardInterrupt:
        return finish(1, "interrupted")


if __name__ == "__main__":
    sys.exit(main())
