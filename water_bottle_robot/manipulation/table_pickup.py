"""
Pick a water bottle up off a TABLE and hold it. Separate from the person handoff
(handoff_ros / handoff_real); it only reuses their arm motions.

Park the robot beside the table with the bottle on its RIGHT, then measure:
  --distance      m, sideways from the middle of the base (between the drive wheels) to the bottle's center
  --table-height  m, floor to table top

    # on your computer, no robot: simulated table
    ros2 run water_bottle_robot table_pickup --distance 0.70 --table-height 0.75 --sim --viewer

    # on the robot, terminal 1: the driver
    ros2 launch stretch_core stretch_driver.launch.py mode:=position
    # on the robot, terminal 2: first reach without grabbing, then for real
    ros2 run water_bottle_robot table_pickup --distance 0.70 --table-height 0.75 --dry-run
    ros2 run water_bottle_robot table_pickup --distance 0.70 --table-height 0.75

It raises the lift, unfolds the gripper, reaches over the table, grips, LIFTS the
bottle, then pulls the arm in. At the end it waits for you to take the bottle;
--keep leaves it in the gripper instead (to drive to the fountain).

Safety: asks before moving, half speed by default, stops on Ctrl-C or the run-stop.
"""
import argparse
import dataclasses
import sys
import time

from water_bottle_robot.manipulation.handoff_controller import (
    Kinematics, Limits, Result, grasp_height, plan_reach, run_handoff)

UNFOLD_ARM = 0.10    # m: arm out this far before the gripper unfolds, or it can hit the lift's rail
LIFT_OFF = 0.05      # m: raise the bottle this far before pulling the arm in

# The gripper can't unfold above lift 0.75 m (it would hit the robot's head), so for a taller table it
# swings out BELOW the table top and then rises. That needs the table's edge to be out of its way.
TALL_TABLE = 0.80    # m
TALL_TABLE_EDGE = 0.60   # m, middle of the base to the table's near edge (sim: hits at 0.55, clear at 0.60)


def make_plan(distance, table_height, bottle_height=0.20, grasp_above=0.10, speed=0.5, table_edge=None):
    """(kin, lim, spot, problem). problem is "" if the robot can do it.
    The table takes the place of the person's hand in the handoff code."""
    kin, lim = Kinematics(), Limits()
    lim = dataclasses.replace(
        lim, lift_speed=lim.lift_speed * speed, arm_speed=lim.arm_speed * speed,
        arm_approach_speed=lim.arm_approach_speed * speed, wrist_speed=lim.wrist_speed * speed,
        hand_clearance=grasp_above, take_lift=LIFT_OFF, release_wait=0.5,
        unfold_arm=UNFOLD_ARM)
    spot = {"axis_xy": (kin.gx, -distance), "hand_top_z": table_height, "top_z": table_height + bottle_height}
    if table_height > TALL_TABLE and (table_edge is None or table_edge < TALL_TABLE_EDGE):
        return kin, lim, spot, (
            f"tables over {TALL_TABLE:.2f} m: the gripper could hit the table's edge. Park so the near edge is at "
            f"least {TALL_TABLE_EDGE:.2f} m from the middle of the base, and pass what you measured as --table-edge")
    z, ok, _ = grasp_height(spot["hand_top_z"], spot["top_z"], lim)
    if not ok:
        return kin, lim, spot, (f"bottle too short: needs to be at least {grasp_above + lim.top_margin:.2f} m tall "
                                "(or lower --grasp-above)")
    plan = plan_reach((*spot["axis_xy"], z), kin, lim)
    if not plan.feasible:
        return kin, lim, spot, plan.reason
    if plan.lift + LIFT_OFF > kin.lift_max - 0.02:
        return kin, lim, spot, "table too high: no room to lift the bottle off it"
    return kin, lim, spot, ""


def pickup(robot, kin, lim, res, dry_run=False, align=False):
    """The motion, as a generator (one step per control tick)."""
    return run_handoff(robot, kin, lim, res, give_back=False, dry_run=dry_run, stow=False, align=align)


# ---------- simulation ----------

def simulate(distance, table_height, table_edge=0.50, bottle_error=(0.0, 0.0), viewer=False, dry_run=False,
             bottle=None, **plan_args):
    """Run the pickup in MuJoCo with a real table. table_edge: m from the middle of the base to the
    table's near edge. bottle_error: how far (x, y) the bottle is from where you measured it."""
    import random

    import mujoco
    from water_bottle_robot.manipulation import handoff_scene, handoff_sim

    bottle = bottle or handoff_scene.BottleSpec()
    kin, lim, spot, problem = make_plan(distance, table_height, table_edge=table_edge, **plan_args)
    if problem:
        return {"passed": False, "reason": problem}

    # handoff_scene has no table: add one next to the bottle while the scene is built
    depth = 0.60
    table = (f'<geom name="table" type="box" size="0.6 {depth / 2} 0.015" '
             f'pos="0 {-(table_edge + depth / 2)} {table_height - 0.015}" rgba="0.6 0.45 0.3 1"/>')
    original = handoff_scene._bottle_xml
    handoff_scene._bottle_xml = lambda b: original(b) + table
    try:
        sim = handoff_sim.Sim(handoff_sim.Scenario(bottle=bottle))
    finally:
        handoff_scene._bottle_xml = original
    m, d = sim.m, sim.d

    robot = handoff_sim.SimRobot(sim, random.Random(0), 0.0)
    robot.estimate_bottle = lambda: dict(spot)      # the measured spot, as on the real robot
    qa = m.jnt_qposadr[m.joint("bottle_free").id]
    d.qpos[qa:qa + 3] = [kin.gx + bottle_error[0], -distance + bottle_error[1], table_height + 0.001]
    d.qpos[qa + 3:qa + 7] = [1, 0, 0, 0]
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)

    table_id, bottle_id = m.geom("table").id, m.body("bottle").id
    is_robot = m.body_rootid[m.geom_bodyid] == m.body("base_link").id
    hits, dragged = set(), 0.0
    res = Result()
    gen = pickup(robot, kin, lim, res, dry_run)
    steps = max(1, round(handoff_sim.CTRL_DT / m.opt.timestep))
    view = None
    if viewer:
        from mujoco import viewer as mj_viewer
        view = mj_viewer.launch_passive(m, d)
    wall0, shown = time.time() - d.time, 0
    for _ in gen:
        robot.apply()
        for _ in range(steps):
            mujoco.mj_step(m, d)
        for c in d.contact[:d.ncon]:
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if a == table_id and is_robot[b]:
                    hits.add(m.body(m.geom_bodyid[b]).name)
                if a == table_id and m.geom_bodyid[b] == bottle_id and res.phase in ("RETRACT", "HOLD"):
                    dragged += handoff_sim.CTRL_DT
        if view is not None:
            while shown < len(res.log):
                print(*res.log[shown])
                shown += 1
            if not view.is_running():
                break
            view.sync()
            time.sleep(max(0.0, d.time - (time.time() - wall0)))
        if d.time > 150:
            res.reason = "timeout"
            break
    raised = float(d.xpos[bottle_id][2] - table_height)
    upright = float(d.xmat[bottle_id].reshape(3, 3)[2, 2])     # 1 = upright
    if view is not None:
        time.sleep(3.0)
        view.close()
    ok = res.ok and not hits and res.timeouts == 0
    if dry_run:
        ok = ok and abs(raised) < 0.01 and upright > 0.98      # bottle still standing on the table
    else:
        ok = ok and raised > 0.03 and upright > 0.98 and dragged == 0.0
    return {"passed": bool(ok), "reason": res.reason, "phase": res.phase, "bottle_raised_m": round(raised, 3),
            "upright": round(upright, 3), "robot_touched_table": sorted(hits), "dragged_s": round(dragged, 2),
            "timeouts": res.timeouts, "time_s": round(float(d.time), 1)}


# ---------- real robot (through stretch_driver) ----------

def run_on_robot(args, kin, lim, spot):
    import rclpy
    from water_bottle_robot.manipulation import handoff_ros
    from water_bottle_robot.manipulation.handoff_real import (
        LOG_COLUMNS, Abort, confirm, hand_over_if_holding, new_log)
    from water_bottle_robot.manipulation.pickup_ros import DRIVER_GOAL_TIMEOUT, set_driver_goal_timeout

    print("connecting to the driver (stretch_driver) ...")
    node, Bool = handoff_ros.make_node()
    log_path, log_file, log = new_log(LOG_COLUMNS[:5] + ["finger_rad", "arm_effort_pct"])
    robot = handoff_ros.RosRobot(node, spot, close_pct=args.close_pct, log=log)
    node.create_subscription(Bool, "/is_runstopped", lambda m: setattr(robot, "runstopped", bool(m.data)), 1)
    homed = []
    node.create_subscription(Bool, "/is_homed", lambda m: homed.append(bool(m.data)), 1)
    if args.camera:
        robot.enable_camera()
    try:
        t0 = time.time()
        while not node.joint_state.name and time.time() - t0 < 10.0:
            time.sleep(0.1)
        if not node.joint_state.name:
            print("no /stretch/joint_states from the driver after 10 s")
            return 1
        time.sleep(0.5)      # let /is_runstopped arrive
        if robot.runstopped:
            print("run-stop is pressed: release it and try again.")
            return 1
        problem = handoff_ros.preflight(homed, args.camera, node.count_publishers("/gripper_bottle/point"))
        if problem:
            print(problem)
            return 1
        set_driver_goal_timeout(node, DRIVER_GOAL_TIMEOUT)   # slow moves take longer than the driver's 10 s
        node.switch_to_position_mode()
        if not confirm():
            return 0

        res, t0, shown = Result(), time.time(), 0
        for _ in pickup(robot, kin, lim, res, args.dry_run, args.camera):
            robot.check_safety()
            while shown < len(res.log):
                print(f"[{time.time() - t0:6.1f}s]", *res.log[shown], flush=True)
                shown += 1
            robot.phase = res.phase
            robot.sample(time.time() - t0)
            time.sleep(robot.dt)
        for entry in res.log[shown:]:
            print(f"[{time.time() - t0:6.1f}s]", *entry)
        print("\nRESULT:", "OK" if res.ok else f"FAILED in {res.phase}: {res.reason}")
        # hand_over_if_holding (below) asks you to take the bottle unless this is set
        robot.finished_ok = res.ok and (args.keep or args.dry_run)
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
        hand_over_if_holding(robot)
        log_file.close()
        print("log:", log_path)
        node.destroy_node()
        handoff_ros.shutdown_ros(node)
        if rclpy.ok():
            rclpy.shutdown()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--distance", type=float, required=True, help="m, middle of the base to the bottle's center")
    ap.add_argument("--table-height", type=float, required=True, help="m, floor to table top")
    ap.add_argument("--bottle-height", type=float, default=0.20, help="m (default 0.20)")
    ap.add_argument("--grasp-above", type=float, default=0.10, help="m above the table to grip (default 0.10)")
    ap.add_argument("--speed", type=float, default=0.5, help="0.1 to 1.0 (default 0.5)")
    ap.add_argument("--close-pct", type=float, default=-80.0, help="squeeze; -100 is hardest (default -80)")
    ap.add_argument("--dry-run", action="store_true", help="reach to the bottle with the gripper open, then come back")
    ap.add_argument("--keep", action="store_true", help="keep holding the bottle when done")
    ap.add_argument("--camera", action="store_true",
                    help="fine-tune with the gripper camera (needs d405_basic.launch.py + gripper_bottle_detector)")
    ap.add_argument("--sim", action="store_true", help="simulate it on this computer; no robot needed")
    ap.add_argument("--viewer", action="store_true", help="with --sim: watch it")
    ap.add_argument("--table-edge", type=float, help="m, middle of the base to the table's near edge. Needed for "
                    f"tables over {TALL_TABLE:.2f} m (--sim uses 0.50 if not given)")
    argv = sys.argv[1:] if argv is None else argv
    args = ap.parse_args(argv)
    if not 0.1 <= args.speed <= 1.0:
        ap.error("--speed must be between 0.1 and 1.0")
    if not 0.07 <= args.grasp_above <= 0.20:
        ap.error("--grasp-above must be between 0.07 and 0.20 (lower and the fingertips hit the table)")
    if args.sim and args.camera:
        ap.error("--camera doesn't work with --sim")

    plan_args = dict(bottle_height=args.bottle_height, grasp_above=args.grasp_above, speed=args.speed)
    kin, lim, spot, problem = make_plan(args.distance, args.table_height, table_edge=args.table_edge, **plan_args)
    if problem:
        print("can't do this:", problem)
        return 2
    if args.sim:
        out = simulate(args.distance, args.table_height, args.table_edge or 0.50, viewer=args.viewer,
                       dry_run=args.dry_run, **plan_args)
        print(out)
        return 0 if out["passed"] else 1
    return run_on_robot(args, kin, lim, spot)


if __name__ == "__main__":
    sys.exit(main())
