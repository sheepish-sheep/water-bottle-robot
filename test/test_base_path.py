"""Smooth base paths (manipulation/base_path.py): the curve, the clearance check, the follower."""
import math

import numpy as np
import pytest

from water_bottle_robot.manipulation.base_path import PathAborted, follow_path, hermite, plan_smooth_path
from water_bottle_robot.perception.occupancy import LocalMap


class Base:
    """A unicycle base that does exactly what it's told (+ optional push sideways)."""
    dt = 0.05

    def __init__(self, pose=(0.0, 0.0, 0.0), push=0.0):
        self.pose, self.push = np.array(pose, float), push
        self.stops, self.cmds = 0, 0

    def base_pose(self):
        return tuple(self.pose)

    def drive_velocity(self, v, w):
        self.cmds += 1
        x, y, yaw = self.pose
        self.pose += [v * self.dt * math.cos(yaw) - self.push * self.dt * math.sin(yaw),
                      v * self.dt * math.sin(yaw) + self.push * self.dt * math.cos(yaw), w * self.dt]

    def stop_base(self):
        self.stops += 1


def follow(base, path, **kw):
    g = follow_path(base, path, 0.12, 0.4, **kw)
    try:
        while True:
            next(g)
    except StopIteration as e:
        return e.value


def table_grid(edge=1.35):
    from test_perception import _table_points
    g = LocalMap(center=(1.0, 0.0))
    g.add_points(_table_points(edge + 0.4, 0.0, 0.8, 2.4, 0.74), ignore=[(edge + 0.15, 0.3)])
    return g


def test_the_curve_ends_at_the_goal_along_its_heading():
    for rev in (False, True):
        p = hermite((0, 0, 0), (0.8, 0.5, math.pi / 2), 0.9, rev)
        assert p.pts[0] == pytest.approx([0, 0]) and p.pts[-1] == pytest.approx([0.8, 0.5])
        assert math.cos(p.heading[-1] - math.pi / 2) == pytest.approx(1.0, abs=1e-3)   # arrives at the goal yaw
        assert math.cos(p.heading[0] - p.turn0) == pytest.approx(1.0, abs=1e-3)        # leaves along the base


def test_plans_a_clear_curve_beside_the_table():
    grid, bottle = table_grid(), (1.50, 0.3)
    p = plan_smooth_path(grid, bottle, (0.0, 0.0, 0.0), [0.665, 0.705])
    assert p is not None
    gx, gy, gyaw = p.goal
    assert gx < 1.35 and abs(math.sin(gyaw)) > 0.95          # beside the edge, heading along it (arm toward it)
    for (x, y), h in zip(p.pts, p.heading):
        assert grid.free_footprint(x, y, h, margin=0.03)
    # boxed in: nothing
    g2 = LocalMap(center=(1.0, 0.0))
    for rad in np.linspace(0.3, 1.2, 20):
        a = np.linspace(0, 2 * math.pi, 120)
        g2.add_points(np.stack([1.5 + rad * np.cos(a), rad * np.sin(a), np.full(a.size, 0.5)], 1))
    assert plan_smooth_path(g2, (1.5, 0.0), (0.0, 0.0, 0.0), 0.665) is None


@pytest.mark.parametrize("start", [(0, 0, 0), (0, 0, 2.5), (0.3, -0.6, -1.0)])
def test_follows_the_curve_to_the_grasp_pose(start):
    grid = table_grid()
    p = plan_smooth_path(grid, (1.50, 0.3), start, [0.665, 0.705])
    base = Base(start)
    err, err_yaw = follow(base, p)
    assert err < 0.02 and err_yaw < math.radians(2.0)
    assert base.stops == 1


def test_a_base_pushed_off_the_path_stops():
    p = hermite((0, 0, 0), (1.0, 0.4, math.pi / 2), 0.9)
    base = Base(push=0.2)                                  # 20 cm/s sideways: slipping or pushed
    with pytest.raises(PathAborted):
        follow(base, p)
    assert base.stops == 1                                 # stopped on the way out


def test_already_there_only_turns():
    p = hermite((0, 0, 0), (0.01, 0.0, 1.0))
    assert len(p.pts) == 1 and p.turn0 == 0.0 and p.turn1 == pytest.approx(1.0)
    base = Base()
    err, err_yaw = follow(base, p)
    assert err < 0.02 and err_yaw < math.radians(2)


def test_a_short_sideways_shift_turns_in_place_at_the_ends():
    """0.3 m to the side and a 60 deg turn (the real robot's first place run): no curve that
    tight is allowed, so it turns, drives the short straight, turns."""
    p = plan_smooth_path(None, (0.6, 0.7), (0.0, 0.0, 0.0), 0.665)
    assert p is not None
    base = Base()
    err, err_yaw = follow(base, p)
    assert err < 0.02 and err_yaw < math.radians(2)
