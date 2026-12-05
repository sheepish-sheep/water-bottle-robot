"""Staging-pose selection for the two-stage approach (navigation/approach.py): Nav2 gets near,
the precise final controller (here the pickup's smooth curve, base_path.py) does the rest."""
import math
import sys

import numpy as np
import pytest

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from test_perception import _table_points  # noqa: E402

from water_bottle_robot.manipulation.base_path import plan_smooth_path  # noqa: E402
from water_bottle_robot.navigation.approach import NAV_RADIUS, candidates, choose_staging, travel_field  # noqa: E402
from water_bottle_robot.perception.occupancy import LocalMap, grasp_pose_for  # noqa: E402

REACH = [0.665, 0.705]
TABLE = (1.75, 0.0, 0.8, 2.0)          # cx, cy, sx, sy: x 1.35..2.15, y -1..1


def table_grid(bottle=(2.0, 0.0), table=TABLE):
    g = LocalMap(center=(1.0, 0.0))
    g.add_points(_table_points(*table, 0.74), ignore=[bottle])
    return g


def grasp_goals(grid, b):
    goals = [grasp_pose_for(b, math.radians(k * 15), REACH[0]) for k in range(24)]
    return [q for q in goals if grid.free_footprint(*q)]


def on_table(x, y, table=TABLE, pad=0.0):
    cx, cy, sx, sy = table
    return abs(x - cx) < sx / 2 + pad and abs(y - cy) < sy / 2 + pad


def test_bottle_across_the_table_stages_on_the_far_side():
    grid, b, robot = table_grid(), (2.0, 0.0), (0.0, 0.0, 0.0)
    assert plan_smooth_path(grid, b, robot, REACH) is None          # no curve from here: the table's in the way
    finish = lambda p: plan_smooth_path(grid, b, p, REACH) is not None   # noqa: E731
    st = choose_staging(grid, grasp_goals(grid, b), robot, finish)
    assert st is not None
    x, y, yaw = st.pose
    assert finish(st.pose)                                         # the curve can start there
    assert grid.free_footprint(x, y, yaw, margin=0.10)             # clear, with Nav2's slack
    assert not on_table(x, y, pad=0.25)
    assert x > 2.15 or abs(y) > 1.0                                # beside / behind the table, not in front
    # Nav2 has to go around: the map distance is much longer than the straight line
    assert st.travel > math.hypot(x, y) + 0.5
    gx, gy, _ = st.goal
    assert 0.5 <= math.hypot(x - gx, y - gy) <= 1.05              # "get within ~0.5-1 m" of the goal


def test_the_staging_pose_is_reachable_on_the_inflated_map():
    grid, robot = table_grid(), (0.0, 0.0, 0.0)
    f = travel_field(grid, robot[:2])
    st = choose_staging(grid, grasp_goals(grid, (2.0, 0.0)), robot,
                        lambda p: plan_smooth_path(grid, (2.0, 0.0), p, REACH) is not None)
    i, j = grid.cell(*st.pose[:2])
    assert np.isfinite(f[i, j]) and f[i, j] == pytest.approx(st.travel)
    assert not grid.inflated(NAV_RADIUS)[i, j]
    # a cell on the table top is unreachable
    i, j = grid.cell(1.75, 0.0)
    assert np.isinf(f[i, j])


def test_walled_in_goal_has_no_staging_pose():
    # the table plus walls all around its far side: the far side can't be reached
    grid, b, robot = table_grid(), (2.0, 0.0), (0.0, 0.0, 0.0)
    for x0, y0, sx, sy in [(2.8, 0.0, 0.1, 3.4), (2.0, 1.6, 1.6, 0.1), (2.0, -1.6, 1.6, 0.1),
                           (1.3, 1.3, 0.1, 0.7), (1.3, -1.3, 0.1, 0.7)]:
        grid.add_points(_table_points(x0, y0, sx, sy, 0.5))
    goals = grasp_goals(grid, b)
    st = choose_staging(grid, goals, robot, lambda p: plan_smooth_path(grid, b, p, REACH) is not None)
    assert st is None


def test_generic_goal_forward_approach_stages_behind_it():
    # e.g. the fountain: face +x at (2, 0) with a wall just past it; the final controller only
    # works driving straight in, from at most 1.1 m and within 20 deg of its heading
    g = LocalMap(center=(1.0, 0.0))
    g.add_points(_table_points(2.6, 0.0, 0.1, 2.0, 0.8))             # the wall the fountain is on
    g.add_points(_table_points(0.7, 0.0, 0.1, 1.2, 0.8))             # a partition between robot and goal
    goal, robot = (2.0, 0.0, 0.0), (0.0, 0.0, 0.0)

    def finish(p):
        d = math.hypot(goal[0] - p[0], goal[1] - p[1])
        ang = math.atan2(goal[1] - p[1], goal[0] - p[0])
        return d < 1.1 and abs(math.remainder(ang - goal[2], 2 * math.pi)) < math.radians(20) and \
            g.free_path(p, goal[:2])

    st = choose_staging(g, goal, robot, finish, approach="forward")
    assert st is not None
    x, y, yaw = st.pose
    assert 1.0 < x < 2.0 and abs(y) < 0.4                    # behind the goal, past the partition
    assert abs(math.remainder(yaw - 0.0, 2 * math.pi)) < math.radians(20)   # facing the goal


def test_candidates_sit_behind_forward_and_ahead_for_reverse():
    goal = (0.0, 0.0, math.pi / 2)                       # heading +y
    fw = candidates(goal, distances=(0.8,), spread_deg=(0,), approach="forward")
    rv = candidates(goal, distances=(0.8,), spread_deg=(0,), approach="reverse")
    (x, y, yaw), _, _ = fw[0]
    assert (x, y) == pytest.approx((0.0, -0.8), abs=1e-9) and yaw == pytest.approx(math.pi / 2)
    (x, y, yaw), _, _ = rv[0]
    assert (x, y) == pytest.approx((0.0, 0.8), abs=1e-9) and yaw == pytest.approx(math.pi / 2)


def test_does_not_stage_where_the_robot_already_is():
    grid, robot = table_grid(), (0.0, 0.0, 0.0)
    calls = []
    st = choose_staging(grid, (0.6, 0.0, 0.0), robot, lambda p: calls.append(p) or True,
                        distances=(0.6,), spread_deg=(0,), approach="forward")
    assert st is None and calls == []                    # the only candidate is the robot's own spot
