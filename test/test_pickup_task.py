"""The pickup task's logic against a small kinematic fake robot (no MuJoCo, runs in ~1 s).

The fake has the real Stretch geometry (Kinematics), a base that moves exactly, a
head camera that only sees the bottle when pointed at it, and a gripper that holds
the bottle only if it closes with the bottle where it should be.

    python3 -m pytest test/test_pickup_task.py -q
"""
import math

import numpy as np
import pytest

from water_bottle_robot.manipulation.handoff_controller import Kinematics, Limits, Result
from water_bottle_robot.manipulation.pickup_task import Ctx, PickupConfig, give, pickup, release_open, release_stow, search
from water_bottle_robot.manipulation.robot_api import BottleView, PickupRobot

KIN, LIM = Kinematics(), Limits()


class FakeRobot(PickupRobot):
    dt = 0.05

    def __init__(self, bottle_world, bias=(0, 0, 0), bias_until_grasp=0, senses=True, visible=True,
                 head_fov=0.5, slips=False):
        self.pose = np.zeros(3)                      # x, y, yaw in odom
        self.j = {"lift": 0.2, "arm": 0.0, "wrist_yaw": 3.14, "wrist_pitch": -0.4, "wrist_roll": 0.0,
                  "head_pan": 0.0, "head_tilt": -0.3}
        self.targets = {}
        self.bottle_w = np.array(bottle_world, float)
        self.bias, self.bias_until = np.array(bias, float), bias_until_grasp
        self.grasps = 0
        self.holding = False
        self.grip = "closed"
        self.senses_holding = senses
        self.visible, self.head_fov, self.slips = visible, head_fov, slips
        self.t = 0.0
        self.seen_t = {}
        self.base_moves = []
        self.gen = 0

    # --- kinematics ---
    def _R(self):
        c, s = math.cos(self.pose[2]), math.sin(self.pose[2])
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])

    def to_base(self, pw):
        return self._R().T @ (np.asarray(pw) - np.array([self.pose[0], self.pose[1], 0]))

    def grasp_point_base(self):
        return np.array([KIN.gx, KIN.gy0 - self.j["arm"], self.j["lift"] + KIN.gz0])

    def _update_seen(self):
        if not self.visible:
            return
        pb = self.to_base(self.bottle_w)
        ang = math.atan2(pb[1], pb[0])
        d = (ang - self.j["head_pan"] + math.pi) % (2 * math.pi) - math.pi
        if abs(d) < self.head_fov and np.linalg.norm(pb[:2]) < 3.0 and not getattr(self, "head_blind", False):
            self.seen_t["head"] = self.t
            self.hits = getattr(self, "hits", 0) + 1          # measurements, like the tracker's n
            # the head's own measurement: with the fingers closed around the bottle they hide part
            # of the band, which biases the width-based distance and the height (seen on the robot)
            z = pb + np.random.default_rng(int(self.t * 1000)).normal(0, 0.004, 3)
            if self.grip == "closed" and self.grasps and np.linalg.norm(pb[:2] - self.grasp_point_base()[:2]) < 0.1:
                z = z + np.asarray(getattr(self, "gripped_head_bias", (0.0, 0.0, 0.0)))
            self.meas = getattr(self, "meas", []) + [(self.t, z)]
        if self.j["wrist_yaw"] < 0.3 and self.j["arm"] > 0.05:
            gp = self.grasp_point_base()
            if np.linalg.norm(pb[:2] - gp[:2]) < 0.4:
                self.seen_t["gripper"] = self.t
                self.hits = getattr(self, "hits", 0) + 1

    # --- PickupRobot ---
    def now(self):
        return self.t

    def camera_points(self, camera, since):
        return [z for t, z in getattr(self, "meas", []) if t > since] if camera == "head" else []

    def arm_effort(self):
        """Arm motor effort (pct): a little jitter; a person pulling on the held bottle after tug_at
        (seconds of robot time) makes it drop by 12."""
        tug_at = getattr(self, "tug_at", None)
        pulled = tug_at is not None and self.t >= tug_at and self.holding
        return 0.5 * math.sin(self.t * 37.0) - (12.0 if pulled else 0.0)

    def gripper_effort(self):
        if not getattr(self, "reports_effort", True):
            return None
        if self.grip != "closed":
            return 1.0
        return 30.0 if self.holding else 6.0

    def joint(self, name):
        return self.j[name]

    def move(self, joint, target, speed):
        self.targets[joint] = float(target)
        if joint == "head_pan":
            self.pan_speed = float(speed)        # the head pans at its commanded speed (sweeps)

    def set_gripper(self, opening):
        self.grip = opening
        if opening == "open":
            self.holding = False
        elif self.j["arm"] < 0.05:          # closing with the arm in (folding up to drive): not a grasp
            self.holding = False
        else:
            pb = self.to_base(self.bottle_w)
            axis_expected = self.grasp_point_base() + np.array([0, LIM.grasp_depth, 0])
            ok = np.linalg.norm(pb[:2] - axis_expected[:2]) < 0.025
            self.grasps += 1
            self.holding = ok
            self.held_offset = pb - axis_expected          # the bottle keeps its place in the fingers

    def gripper_holding(self):
        return self.holding and self.grip == "closed"

    def turn_base(self, angle, speed):
        self.base_moves.append(("turn", angle))
        self.pose[2] += angle

    def translate_base(self, dx, speed):
        self.base_moves.append(("drive", dx))
        self.pose[0] += dx * math.cos(self.pose[2])
        self.pose[1] += dx * math.sin(self.pose[2])

    def base_pose(self):
        return tuple(self.pose)

    drives_velocity = True
    vel = (0.0, 0.0)
    velocity_drives = 0          # how many velocity drives were started (smooth paths)

    def drive_velocity(self, v, w):
        if self.vel == (0.0, 0.0) and not getattr(self, "_driving", False):
            self.velocity_drives += 1
        self._driving = True
        self.vel = (float(v), float(w))

    def stop_base(self):
        self.vel, self._driving = (0.0, 0.0), False

    def look_at(self, point_base, speed=1.0):
        self.targets["head_pan"] = math.atan2(point_base[1], point_base[0])
        self.pan_speed = None

    def bottle(self):
        if not self.seen_t:
            return None
        age = self.t - max(self.seen_t.values())
        if age > 3.0:
            return None
        bias = self.bias if self.grasps < self.bias_until else np.zeros(3)
        pb = self.to_base(self.bottle_w) + bias
        sig = 0.008 if (self.t - self.seen_t.get("gripper", -9)) < 0.6 else 0.03
        return BottleView(pb, np.eye(3) * sig ** 2, age, {k: self.t - v for k, v in self.seen_t.items()},
                          max(1, getattr(self, "hits", 0)), self.gen)

    def forget_bottle(self):
        self.seen_t = {}
        self.hits = 0
        self.gen += 1

    def _step(self):
        self.t += self.dt
        v, w = self.vel
        self.pose[0] += v * self.dt * math.cos(self.pose[2])
        self.pose[1] += v * self.dt * math.sin(self.pose[2])
        self.pose[2] += w * self.dt
        for k, v in self.targets.items():
            sp = getattr(self, "pan_speed", None) if k == "head_pan" else None
            if sp:
                step = sp * self.dt
                self.j[k] += max(-step, min(step, v - self.j[k]))
            else:
                self.j[k] = v
        if self.holding:
            # the bottle moves with the gripper (it's in it)
            if self.slips and self.j["lift"] > 0:
                self.holding = False
            else:
                held = self.grasp_point_base() + np.array([0, LIM.grasp_depth, 0]) + self.held_offset
                self.bottle_w = self._R() @ held + np.array([self.pose[0], self.pose[1], 0])
        self._update_seen()

    def _waitgen(self, ticks):
        for _ in range(ticks):
            self._step()
            yield

    def wait_motion(self, timeout=15.0):
        yield from self._waitgen(3)
        return True

    def wait_gripper(self, timeout=3.0):
        yield from self._waitgen(3)
        return True

    def wait(self, seconds):
        yield from self._waitgen(max(1, int(seconds / self.dt)))


def run(robot, **cfg):
    res = Result()
    gen = pickup(robot, PickupConfig(bottle_height=0.27, **cfg), res)
    for i, _ in enumerate(gen):
        robot._step()
        assert i < 20000, res.log[-10:]
    return res


@pytest.mark.parametrize("xy", [(0.0, -0.66), (1.2, 0.3), (-0.8, 0.9), (0.4, 1.5), (-1.3, -0.4), (0.3, -0.35)])
def test_finds_and_picks_up_the_bottle_from_anywhere(xy):
    r = FakeRobot((xy[0], xy[1], 0.88))
    res = run(r)
    assert res.ok, res.log
    assert r.holding
    names = [n for n, _ in res.log]
    assert names.index("PLACE_BASE") < names.index("REACH") < names.index("GRASP")


def test_needs_no_base_move_when_already_on_the_arm_line():
    r = FakeRobot((KIN.gx, KIN.gy0 - 0.30 + LIM.grasp_depth, 0.88))
    r.j["head_pan"] = -math.pi / 2
    res = run(r)
    assert res.ok and r.base_moves == []


def test_a_missed_first_grasp_is_retried():
    # the first approach is aimed 4 cm short (a bad estimate); after the miss it's right
    r = FakeRobot((1.0, 0.2, 0.88), bias=(0, 0.04, 0), bias_until_grasp=1)
    res = run(r)
    assert res.ok, res.log
    assert [n for n, _ in res.log].count("MISS") == 1 and r.grasps >= 2


def test_vision_checks_the_grasp_when_the_gripper_cant_tell():
    r = FakeRobot((1.0, 0.2, 0.88), senses=False)
    res = run(r)
    assert res.ok
    assert any(n == "VERIFY" and "head: rose" in s for n, s in res.log)


def test_grasp_check_survives_the_fingers_biasing_the_head():
    # the real robot's failure: once gripped, the head saw the bottle ~5 cm off and 4.5 cm LOWER
    # (fingers hiding part of the band). Comparing the head with itself before/after the lift
    # cancels that; the old check (head vs the fused estimate before closing) failed every grasp
    r = FakeRobot((1.0, 0.2, 0.88), senses=False)
    r.gripped_head_bias = (0.04, 0.03, -0.045)
    r.reports_effort = False
    res = run(r)
    assert res.ok, res.log[-5:]
    assert not any(n == "MISS" for n, _ in res.log)


def test_gripper_effort_decides_when_the_head_cant_see():
    r = FakeRobot((1.0, 0.2, 0.88), senses=False)
    gen_ok = run_with_blind_verify(r)
    assert gen_ok.ok and any(n == "VERIFY" and "effort 30.0 vs 6.0" in s for n, s in gen_ok.log)
    # low effort only proves a miss once it's been checked on the robot (an empty close stalls too)
    r2 = FakeRobot((1.0, 0.2, 0.88), senses=False, slips=True)
    res2 = run_with_blind_verify(r2)
    assert any(n == "UNVERIFIED" for n, s in res2.log) and not any(n == "MISS" for n, s in res2.log)
    r3 = FakeRobot((1.0, 0.2, 0.88), senses=False, slips=True)
    res3 = run_with_blind_verify(r3, PickupConfig(bottle_height=0.27, grip_effort_rejects=True))
    assert not res3.ok and any(n == "MISS" and "gripper effort" in s for n, s in res3.log)


def run_with_blind_verify(r, cfg=None):
    """Run a pickup where the head camera sees nothing during the grasp check."""
    res = Result()
    gen = pickup(r, cfg or PickupConfig(bottle_height=0.27), res)
    for i, _ in enumerate(gen):
        r.head_blind = res.phase == "GRASP"
        r._step()
        assert i < 20000
    return res


def test_vision_catches_a_grasp_that_didnt_hold():
    r = FakeRobot((1.0, 0.2, 0.88), senses=False, slips=True)
    res = run(r)
    assert not res.ok
    assert any(n == "MISS" and "head camera says" in s for n, s in res.log)


def test_gives_up_cleanly_when_there_is_no_bottle():
    r = FakeRobot((1.0, 0.2, 0.88), visible=False)
    res = run(r)
    assert not res.ok and "didn't find" in res.reason
    assert r.j["arm"] == 0.0 and r.grasps == 0


@pytest.mark.parametrize("stage, moved_arm", [("search", False), ("place", False), ("reach", True)])
def test_stop_after_a_stage(stage, moved_arm):
    r = FakeRobot((1.0, 0.2, 0.88))
    res = run(r, stop_after=stage)
    assert res.ok and "stopped after" in res.reason and r.grasps == 0
    assert r.j["arm"] == 0.0


def test_handoff_grasps_above_the_hand_and_waits_for_the_release():
    r = FakeRobot((1.1, -0.3, 0.88))
    res = run(r, scenario="handoff", hand_top_above_bottom=0.09)
    names = [n for n, _ in res.log]
    assert res.ok and "TAKE" in names and "LIFT" not in names
    # grasp height = the bottle's bottom (mid - H/2) + hand top + 7 cm clearance
    prepare = [s for n, s in res.log if n == "PREPARE"][-1]
    lift = float(prepare.split()[-1])
    assert lift + KIN.gz0 == pytest.approx(0.88 - 0.27 / 2 + 0.09 + 0.07, abs=0.02)


def test_no_clear_way_fails_cleanly():
    from water_bottle_robot.perception.occupancy import LocalMap
    r = FakeRobot((1.5, 0.0, 0.88))
    grid = LocalMap(center=(1.0, 0.0))
    for rad in np.linspace(0.3, 1.2, 20):              # clutter all around the bottle
        a = np.linspace(0, 2 * math.pi, 120)
        grid.add_points(np.stack([1.5 + rad * np.cos(a), rad * np.sin(a), np.full(a.size, 0.5)], 1))
    r.obstacle_map = lambda: grid
    res = run(r)
    assert not res.ok and "no clear way" in res.reason
    assert r.base_moves == [] and r.j["arm"] == 0.0


def _search_time(r, mode, **cfg_kw):
    import dataclasses
    cfg = dataclasses.replace(PickupConfig(), search_mode=mode, **cfg_kw)
    res = Result()
    ctx = Ctx(r, cfg, res)
    gen = search(ctx)
    t0 = r.t
    try:
        while True:
            next(gen)
            r._step()
            r._update_seen()
    except StopIteration as e:
        return e.value, r.t - t0, res


def test_sweep_finds_the_bottle_faster_than_the_grid():
    # bottle behind-left: neither search starts facing it
    sweep_found, sweep_t, res = _search_time(FakeRobot((-0.3, 1.2, 0.88)), "sweep")
    grid_found, grid_t, _ = _search_time(FakeRobot((-0.3, 1.2, 0.88)), "grid")
    assert sweep_found and grid_found
    assert any(n == "FOUND" and "sweep" in s for n, s in res.log)
    assert sweep_t < 12.0, sweep_t
    assert sweep_t < grid_t, (sweep_t, grid_t)      # the fake has no settling: the grid costs far more on the robot


def test_sweep_stops_the_head_on_the_bottle():
    r = FakeRobot((0.2, 1.0, 0.88))
    found, _, _ = _search_time(r, "sweep")
    assert found
    ang = math.atan2(1.0, 0.2)
    for _ in range(20):                       # the head was told to stop: it stays near the bottle
        r._step()
    d = (ang - r.j["head_pan"] + math.pi) % (2 * math.pi) - math.pi
    assert abs(d) < r.head_fov


def test_sweep_turns_the_base_and_gives_up_when_nothing_is_there():
    r = FakeRobot((1.0, 0.2, 0.88), visible=False)
    found, t, res = _search_time(r, "sweep")
    assert not found
    assert [m for m in r.base_moves if m[0] == "turn"] and t < 120


class LateReports(FakeRobot):
    """The localizer only reports what the head sees after `delay` s (it was just started)."""
    delay = 0.4

    def bottle(self):
        return None if self.t < self.delay else super().bottle()


def test_sweep_first_looks_where_the_head_points():
    # the head already faces the bottle, but the first report comes late: don't sweep away
    r = LateReports((1.0, -0.1, 0.88))
    r._update_seen()
    found, t, _ = _search_time(r, "sweep")
    assert found and t < 1.0
    assert abs(r.j["head_pan"] - math.atan2(-0.1, 1.0)) < 0.05     # it stayed on the bottle (centered it)


class PanLog(FakeRobot):
    def _step(self):
        super()._step()
        self.pans = getattr(self, "pans", []) + [self.j["head_pan"]]


def test_sweep_never_winds_the_head_past_its_cable_limits():
    # nothing to find: the sweep goes back and forth across the range and never wraps around
    r = PanLog((1.0, 0.2, 0.88), visible=False)
    _search_time(r, "sweep")
    pans = np.array(r.pans)
    assert pans.min() >= -4.04 and pans.max() <= 1.73
    assert np.abs(np.diff(pans)).max() < 0.1          # no jumps: every move is a sweep, both ways
    assert pans.min() < -3.3 and pans.max() > 1.5


class Ghosts(FakeRobot):
    """Something green flashes in view for ONE frame when the head pans past `ghost_pan`
    (what stopped the first real sweep), as the localizer would report it: a fresh track."""
    ghost_pan, ghost_at = 1.2, np.array([0.5, 1.2, -1.8])

    def _update_seen(self):
        super()._update_seen()
        prev = getattr(self, "_prev_pan", self.j["head_pan"])
        if min(prev, self.j["head_pan"]) <= self.ghost_pan <= max(prev, self.j["head_pan"]):
            self.ghost_t = self.t
        self._prev_pan = self.j["head_pan"]

    def bottle(self):
        if self.t - getattr(self, "ghost_t", -9) < 0.3:        # reported until the next frames say otherwise
            return BottleView(self.ghost_at.copy(), np.eye(3) * 0.05 ** 2, 0.0, {"head": 0.0}, 1, self.gen + 100)
        return super().bottle()

    def forget_bottle(self):
        super().forget_bottle()
        self.ghost_t = -9


def test_sweep_ignores_a_one_frame_false_sighting():
    # head starts at pan 0 and sweeps left first (to +1.6) past the ghost at +1.2; the bottle
    # is to the right (pan ~ -1.2): only reached on the way back
    r = Ghosts((0.4, -1.0, 0.88))
    found, t, res = _search_time(r, "sweep")
    assert found
    assert any(n == "REJECT" for n, _ in res.log)
    v = r.bottle()
    assert np.linalg.norm(v.position[:2] - np.array([0.4, -1.0])) < 0.05     # the real one
    assert t < 40, t


def test_a_real_bottle_is_confirmed_quickly():
    r = FakeRobot((0.2, 1.0, 0.88))
    found, t, res = _search_time(r, "sweep")
    assert found and not any(n == "REJECT" for n, _ in res.log)


def test_places_the_base_with_one_smooth_curve_next_to_a_table():
    """With an obstacle map and a velocity-driven base: survey, one curve to a clear grasp pose
    beside the table (no turn-drive-turn), then the pickup."""
    from water_bottle_robot.perception.occupancy import LocalMap
    import sys
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from test_perception import _table_points
    r = FakeRobot((1.40, 0.6, 0.88))
    grid = LocalMap(center=(1.0, 0.0))
    grid.add_points(_table_points(1.75, 0.6, 0.8, 2.0, 0.74), ignore=[(1.40, 0.6)])     # near edge x = 1.35
    r.obstacle_map = lambda: grid
    res = run(r)
    assert res.ok, res.log[-6:]
    names = [n for n, _ in res.log]
    assert "PATH" in names and "ROUTE" not in names
    assert r.velocity_drives >= 1 and not [m for m in r.base_moves if m[0] == "drive"]
    x, y, yaw = r.pose
    assert x < 1.35 and grid.free_footprint(x, y, yaw)            # stopped beside the table, not in it


class WristLog(FakeRobot):
    """Records the arm's extension at every step where the wrist yaw moved."""
    def _step(self):
        arm0, yaw0 = self.j["arm"], self.j["wrist_yaw"]
        super()._step()
        if abs(self.j["wrist_yaw"] - yaw0) > 1e-6:
            self.swings = getattr(self, "swings", []) + [min(arm0, self.j["arm"])]


@pytest.mark.parametrize("stop", [None, "reach"])
def test_the_wrist_only_swings_with_the_arm_out(stop):
    # at arm 0 the gripper's swing hits the lift's rail (real robot): every fold and unfold,
    # including the travel pose at the start and the unfold before the reach, has the arm out
    r = WristLog((0.4, 1.5, 0.88))
    res = run(r, stop_after=stop)
    assert res.ok, res.log[-6:]
    assert r.swings and min(r.swings) >= 0.089, r.swings


def test_the_wrist_swings_once_at_most_and_stays_straight():
    # the travel pose keeps the wrist straight: a run that starts folded (Hello Robot's stow) swings
    # it out once, with the arm out; one that starts straight never swings it
    r = WristLog((0.4, 1.5, 0.88))
    res = run(r)
    assert res.ok and len(r.swings) <= 2, r.swings      # one swing (2 steps at most in the fake)
    r2 = WristLog((0.4, 1.5, 0.88))
    r2.j["wrist_yaw"] = 0.0
    res2 = run(r2)
    assert res2.ok and not getattr(r2, "swings", []), r2.swings


class NavFakeRobot(FakeRobot):
    """A FakeRobot with a navigation stack: navigate_to follows the shortest path on the obstacle
    map (for a 0.30 m disk, as local_nav.launch.py's planner), at 0.25 m/s, and records it."""
    navigates = True

    def __init__(self, *a, grid=None, **kw):
        super().__init__(*a, **kw)
        self.grid, self.nav_goals, self.nav_trace = grid, [], []

    def navigate_to(self, x, y, yaw, xy_tol=0.15, yaw_tol=0.30, timeout=120.0):
        from water_bottle_robot.navigation.approach import travel_field
        self.nav_goals.append((x, y, yaw))
        g = self.grid
        field = travel_field(g, (x, y))                       # distance TO the goal: walk downhill
        i, j = g.cell(*self.pose[:2])
        assert np.isfinite(field[i, j]), "fake Nav2: no path"
        while field[i, j] > 0:
            nb = [(field[i + di, j + dj], i + di, j + dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]
            _, i2, j2 = min(nb)
            tx, ty = g.origin + (np.array([i2, j2]) + 0.5) * g.res
            self.pose[2] = math.atan2(ty - self.pose[1], tx - self.pose[0])
            self.pose[:2] = tx, ty
            self.nav_trace.append(tuple(self.pose))
            i, j = i2, j2
            for _ in range(max(1, int(g.res / 0.25 / self.dt))):
                self._step()
                yield
        self.pose[:] = x, y, yaw
        yield
        return True, ""


def test_bottle_across_a_table_navigates_to_a_staging_pose_then_curves_in():
    """The bottle is on the FAR side of a wide table: no clear curve from the start, so the task
    has the robot navigate around the table to a staging pose, re-surveys, and curves in."""
    from water_bottle_robot.perception.occupancy import LocalMap
    import sys
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from test_perception import _table_points
    grid = LocalMap(center=(1.0, 0.0))
    grid.add_points(_table_points(1.75, 0.0, 0.8, 2.0, 0.74), ignore=[(2.0, 0.0)])   # x 1.35..2.15, y -1..1
    r = NavFakeRobot((2.0, 0.0, 0.88), grid=grid)
    r.obstacle_map = lambda: grid
    res = run(r)
    assert res.ok, res.log[-8:]
    names = [n for n, _ in res.log]
    assert len(r.nav_goals) == 1
    assert names.index("NAVIGATE") < names.index("STAGED") < names.index("PATH") < names.index("REACH")
    assert "ROUTE" not in names and not [m for m in r.base_moves if m[0] == "drive"]
    assert r.velocity_drives >= 1
    occ = grid.inflated(0.2)                       # the navigation went AROUND the table
    assert not any(occ[grid.cell(x, y)] for x, y, _ in r.nav_trace)
    x, y, yaw = r.pose
    assert grid.free_footprint(x, y, yaw) and (x > 2.15 or abs(y) > 1.0)
    assert r.holding


def test_without_navigation_the_old_route_still_runs():
    from water_bottle_robot.perception.occupancy import LocalMap
    import sys
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from test_perception import _table_points
    grid = LocalMap(center=(1.0, 0.0))
    grid.add_points(_table_points(1.75, 0.0, 0.8, 2.0, 0.74), ignore=[(2.0, 0.0)])
    r = FakeRobot((2.0, 0.0, 0.88))
    r.obstacle_map = lambda: grid
    res = run(r)
    names = [n for n, _ in res.log]
    assert "NAVIGATE" not in names and "NO_PATH" in names


def test_a_bottle_remembered_from_an_earlier_run_doesnt_skip_the_search():
    # robot 3061: the localizer still held a false sighting from the previous run, so the full run
    # went straight to placing the base. Now the run forgets it and must see the bottle itself.
    r = FakeRobot((1.0, 0.2, 0.88))
    r.seen_t["head"], r.hits = 0.0, 10                 # "seen" before this run started
    forgot = []
    orig = r.forget_bottle
    r.forget_bottle = lambda: (forgot.append(r.t), orig())
    res = run(r)
    assert res.ok and forgot and forgot[0] == 0.0


def test_a_sighting_on_the_robot_itself_is_never_the_bottle():
    r = FakeRobot((-0.08, 0.0, 0.90))                  # where the real robot "found" it: its own mast
    res = Result()
    gen = pickup(r, PickupConfig(), res)
    for i, _ in enumerate(gen):
        r._step()
        if i > 3000:
            break
    assert not res.ok
    assert any(n == "REJECT" and "on the robot itself" in s for n, s in res.log)
    assert not any(n in ("PLACE_BASE", "PATH") for n, _ in res.log)


def _drive(robot, gen, res):
    for i, _ in enumerate(gen):
        robot._step()
        assert i < 5000, res.log[-10:]
    return res


def test_release_opens_in_place_then_stows():
    r = FakeRobot((1.0, 0.2, 0.88))
    res = run(r)
    assert res.ok and r.holding
    cfg = PickupConfig(bottle_height=0.27)
    joints = {j: r.joint(j) for j in ("lift", "arm", "wrist_yaw")}
    base = r.base_pose()
    res = Result()
    _drive(r, release_open(r, cfg, res), res)
    assert res.ok and r.grip == "open"
    assert not r.gripper_holding()
    # opening moves nothing else: the person holds the bottle where it is
    assert all(abs(r.joint(j) - v) < 1e-6 for j, v in joints.items())
    assert np.allclose(r.base_pose(), base)
    res = Result()
    _drive(r, release_stow(r, cfg, res), res)
    assert res.ok
    assert r.joint("arm") < 0.02 and abs(r.joint("wrist_yaw")) < 0.05
    assert r.grip == "closed"
    assert np.allclose(r.base_pose(), base)


def test_pickup_then_hands_over_when_someone_pulls():
    r = FakeRobot((1.0, 0.2, 0.88))
    r.tug_at = 1e9                       # set once it holds the bottle out (below)
    res = Result()
    gen = pickup(r, PickupConfig(bottle_height=0.27, handover=True), res)
    for i, _ in enumerate(gen):
        r._step()
        if res.phase == "HANDOVER" and r.tug_at > r.t + 100:
            r.tug_at = r.t + 4.0             # someone takes it a few seconds after it's held out
        assert i < 30000, res.log[-10:]
    assert res.ok, res.log
    names = [n for n, _ in res.log]
    assert names.index("CARRY") < names.index("HANDOVER") < names.index("TUG_ARMED") < names.index("RELEASE")
    assert not r.holding and r.grip == "closed"          # let go, then closed the empty gripper with the arm in
    assert r.joint("arm") < 0.02
    rel = res.log[names.index("RELEASE")]
    assert rel                                            # released only after the pull, not on noise
    assert r.t >= r.tug_at


def test_handover_keeps_the_bottle_if_nobody_takes_it():
    r = FakeRobot((1.0, 0.2, 0.88))
    res = run(r, handover=True, handover_timeout=3.0)
    assert not res.ok and "nobody took" in res.reason
    assert r.gripper_holding()                            # never dropped it
    assert r.joint("arm") < 0.02
    assert "RELEASE" not in [n for n, _ in res.log]


class OccludedRobot(FakeRobot):
    """Robot 3061: within ~0.95 m the stowed gripper is between the head and the bottle, so the
    head stops seeing it exactly when the base reaches the grasp pose. The gripper camera sees it
    once the arm is out (FakeRobot's rule)."""

    def _update_seen(self):
        pb = self.to_base(self.bottle_w)
        self.head_blind = bool(np.hypot(pb[0], pb[1]) < 0.95)
        super()._update_seen()


class HeadBiasRobot(FakeRobot):
    """Robot 3061: close up, the gripper hides part of the band from the head, and the head's
    estimate slides (8 cm to the side, 9 cm low) unless the gripper camera sees the bottle."""

    def bottle(self):
        v = super().bottle()
        if v is None:
            return v
        if np.hypot(v.position[0], v.position[1]) < 0.95 and not v.seen_by("gripper"):
            v.position = v.position + np.array([0.08, 0.0, -0.09])
        return v


@pytest.mark.parametrize("xy", [(1.0, -0.9), (0.3, -1.1), (-0.6, -0.9)])
def test_the_head_losing_the_bottle_at_the_grasp_pose_doesnt_stop_the_pickup(xy):
    r = OccludedRobot((xy[0], xy[1], 0.88))
    res = run(r)
    assert res.ok and r.holding, res.log
    assert "REMEMBERED" in [n for n, _ in res.log]


def test_a_head_estimate_that_slides_close_up_doesnt_derail_the_reach():
    r = HeadBiasRobot((1.0, -0.9, 0.88))
    res = run(r)
    assert res.ok and r.holding, res.log
    assert not any("off the arm's line" in s for _, s in res.log), res.log


def test_never_grasps_blind_at_a_remembered_spot():
    # remembered, and the gripper camera never sees it there (it was taken away): no blind grasp
    r = OccludedRobot((1.0, -0.9, 0.88))
    gen = pickup(r, PickupConfig(bottle_height=0.27), Result())
    res = Result()
    gen = pickup(r, PickupConfig(bottle_height=0.27), res)
    for i, _ in enumerate(gen):
        r._step()
        if any(n == "REMEMBERED" for n, _ in res.log):
            r.visible = False                 # gone: neither camera will see it
            r.j["wrist_yaw"] = 1.0            # (FakeRobot's gripper camera needs the wrist straight)
        assert i < 30000
    assert not res.ok and r.grasps == 0, res.log


def test_handoff_with_carry_ends_in_the_travel_pose():
    """--scenario handoff --carry (the fountain trip): after taking the bottle from the hand, fold
    into the travel pose to drive with it. Without --carry it stays where it took it (unchanged)."""
    r = FakeRobot((1.1, -0.3, 0.88))
    res = run(r, scenario="handoff", hand_top_above_bottom=0.09, carry=True)
    names = [n for n, _ in res.log]
    assert res.ok and "TAKE" in names and "CARRY" in names
    assert r.gripper_holding() and r.joint("arm") < 0.02
    r2 = FakeRobot((1.1, -0.3, 0.88))
    res2 = run(r2, scenario="handoff", hand_top_above_bottom=0.09)
    assert res2.ok and "CARRY" not in [n for n, _ in res2.log]


def test_give_hands_over_a_carried_bottle_on_a_pull():
    r = FakeRobot((1.0, 0.2, 0.88))
    assert run(r).ok and r.holding                     # picked up and carried (travel pose)
    base = r.base_pose()
    r.tug_at = 1e9
    res = Result()
    gen = give(r, PickupConfig(bottle_height=0.27), res)
    for i, _ in enumerate(gen):
        r._step()
        if res.phase == "HANDOVER" and r.tug_at > r.t + 100:
            r.tug_at = r.t + 3.0
        assert i < 30000, res.log[-10:]
    assert res.ok, res.log
    assert not r.holding and r.joint("arm") < 0.02
    assert np.allclose(r.base_pose(), base)            # never moves the base


def test_give_keeps_the_bottle_if_nobody_takes_it():
    r = FakeRobot((1.0, 0.2, 0.88))
    assert run(r).ok
    res = Result()
    _drive(r, give(r, PickupConfig(bottle_height=0.27, handover_timeout=3.0), res), res)
    assert not res.ok and "nobody took" in res.reason
    assert r.gripper_holding() and r.joint("arm") < 0.02


def test_strict_grasp_retries_then_aborts_when_it_cant_confirm():
    # senses off, head blind during the check, effort won't reject (default): normally this goes on
    # "as if held". With grasp_if_unsure False it must treat each as a MISS, retry, then abort --
    # so the full trip never drives to the fountain empty-handed.
    r = FakeRobot((1.0, 0.2, 0.88), senses=False, slips=True)
    res = run_with_blind_verify(r, PickupConfig(bottle_height=0.27, grasp_if_unsure=False))
    assert not res.ok
    assert "no grasp after" in res.reason
    assert any(n == "MISS" for n, _ in res.log)                 # it did retry
    assert not any(n == "UNVERIFIED" for n, _ in res.log)       # never "went on as if held"


def test_loose_grasp_is_still_the_default():
    # the default (grasp_if_unsure True) keeps the old behaviour: unconfirmed -> go on as if held
    r = FakeRobot((1.0, 0.2, 0.88), senses=False, slips=True)
    res = run_with_blind_verify(r)
    assert res.ok and any(n == "UNVERIFIED" for n, _ in res.log)
