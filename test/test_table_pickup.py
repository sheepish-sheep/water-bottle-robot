"""Picking a bottle up off a table (water_bottle_robot/manipulation/table_pickup.py).

    python3 -m pytest test/test_table_pickup.py -q            # planning + ROS commands (fake driver)
    python3 -m pytest test/test_table_pickup.py -q -m slow    # MuJoCo, with a real table
"""
import pytest

from water_bottle_robot.manipulation.handoff_controller import Result
from water_bottle_robot.manipulation.table_pickup import LIFT_OFF, make_plan, pickup, simulate


def test_plan_limits():
    assert make_plan(0.70, 0.75)[3] == ""
    assert "too short" in make_plan(0.70, 0.75, bottle_height=0.15)[3]
    assert "too far" in make_plan(0.95, 0.75)[3]
    assert "too close" in make_plan(0.45, 0.75)[3]
    assert make_plan(0.70, 1.06)[3] != ""          # no room left to lift the bottle


def test_tall_table_needs_room_to_unfold():
    assert "--table-edge" in make_plan(0.70, 0.91)[3]
    assert "--table-edge" in make_plan(0.75, 0.91, table_edge=0.55)[3]   # hit the edge in sim
    assert make_plan(0.75, 0.91, table_edge=0.60)[3] == ""


def run_fake(monkeypatch, dry_run):
    pytest.importorskip("hello_helpers.gripper_conversion")
    from test_handoff_ros import Clock, FakeNode
    from water_bottle_robot.manipulation import handoff_real, handoff_ros
    clock = Clock()
    monkeypatch.setattr(handoff_real, "time", clock)
    monkeypatch.setattr(handoff_ros, "time", clock)
    kin, lim, spot, _ = make_plan(0.70, 0.75)
    node, res = FakeNode(), Result()
    robot = handoff_ros.RosRobot(node, spot)
    for _ in pickup(robot, kin, lim, res, dry_run):
        clock.sleep(robot.dt)
    assert res.ok, res.reason
    return node, robot, res


def test_lifts_before_pulling_in_and_keeps_hold(monkeypatch):
    node, robot, res = run_fake(monkeypatch, dry_run=False)
    closed = [i for i, g in enumerate(node.goals) if g.get(robot.GRIPPER) == robot.close_rad]
    after = node.goals[closed[-1] + 1:]
    assert after[0]["joint_lift"][0] == pytest.approx(res.plan.lift + LIFT_OFF)   # up first
    assert after[1]["wrist_extension"][0] == 0.0                                  # then in
    assert not any(robot.GRIPPER in g for g in after)                             # never lets go


def test_dry_run_never_closes_the_gripper(monkeypatch):
    node, robot, _ = run_fake(monkeypatch, dry_run=True)
    assert robot.grip_cmd == "open"


def test_wrist_unfolds_with_the_arm_out(monkeypatch):
    """At arm 0 the gripper's swing can hit the lift's rail (seen on the robot)."""
    node, _, _ = run_fake(monkeypatch, dry_run=True)
    unfold = next(i for i, g in enumerate(node.goals) if "joint_wrist_yaw" in g)
    arm = [g["wrist_extension"][0] for g in node.goals[:unfold] if "wrist_extension" in g]
    assert arm[-1] == pytest.approx(0.10)


@pytest.mark.slow
@pytest.mark.parametrize("height, case", [
    (0.75, {}), (0.75, {"dry_run": True}), (0.80, {"table_edge": 0.30}), (0.75, {"bottle_error": (0.02, 0.0)}),
    (0.91, {"table_edge": 0.60, "distance": 0.75})])
def test_sim(height, case):
    out = simulate(**{"distance": 0.70, "table_height": height, **case})
    assert out["passed"], out
