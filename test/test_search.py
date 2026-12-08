"""
The SCAN (one head sweep all the way round) and the table-edge fit, on a fake robot with realistic
timing: the head moves at its real speeds, the head camera is ~0.73 rad wide, and it can't detect
while the camera turns faster than 0.2 rad/s in the world (motion blur at 15 Hz).
"""
import math

import numpy as np
import pytest

from water_bottle_robot.manipulation.handoff_controller import Result
from water_bottle_robot.manipulation.pickup_task import Ctx, PickupConfig, scan, table_edge
from water_bottle_robot.perception.occupancy import LocalMap

from test_pickup_task import FakeRobot

HEAD_MAX = 2.5        # rad/s, the head's fastest move here
BLUR = 0.2            # rad/s of camera turn above which nothing is detected


class RealisticRobot(FakeRobot):
    def __init__(self, bottle_world, **kw):
        super().__init__(bottle_world, head_fov=0.36, **kw)
        self.turn_left = 0.0                 # rad of a position-mode base turn still to go
        self.turn_rate = 0.0
        self.max_cam_rate_at_detection = 0.0
        self.pans = []

    def turn_base(self, angle, speed):
        self.base_moves.append(("turn", angle))
        self.turn_left, self.turn_rate = float(angle), min(abs(speed), 1.0)

    def look_at(self, point_base, speed=1.0):
        pan = math.atan2(point_base[1], point_base[0])
        for cand in (pan, pan - 2 * math.pi, pan + 2 * math.pi):     # like the real one: in range, else clamped
            if -4.04 <= cand <= 1.73:
                pan = cand
                break
        else:
            pan = min(max(pan, -4.04), 1.73)
        self.targets["head_pan"] = pan
        self.pan_speed = min(speed, HEAD_MAX)

    def move(self, joint, target, speed):
        super().move(joint, target, speed)
        if joint == "head_pan":
            self.pan_speed = min(float(speed), HEAD_MAX)

    def wait_motion(self, timeout=15.0):
        t = 0.0
        while t < timeout:
            moving = abs(self.turn_left) > 1e-6 or abs(self.targets.get("head_pan", self.j["head_pan"])
                                                         - self.j["head_pan"]) > 1e-3
            if not moving:
                return True
            self._step()
            yield
            t += self.dt
        return True

    def _step(self):
        if abs(self.turn_left) > 1e-6:
            d = math.copysign(min(abs(self.turn_left), self.turn_rate * self.dt), self.turn_left)
            self.pose[2] += d
            self.turn_left -= d
        self._blurred = False
        FakeRobot._step(self)               # moves the joints, integrates velocity, then _update_seen
        self.pans.append(self.j["head_pan"])

    def _update_seen(self):
        if getattr(self, "_seen_at", None) == self.t:
            return                          # one camera frame per step (callers may call it twice)
        self._seen_at = self.t
        rate = abs((self.j["head_pan"] - getattr(self, "_pan_prev", self.j["head_pan"]))
                   + (self.pose[2] - getattr(self, "_yaw_prev", self.pose[2]))) / self.dt
        self._pan_prev, self._yaw_prev = self.j["head_pan"], self.pose[2]
        if rate > BLUR:
            return                          # blurred frame: no detection
        before = self.seen_t.get("head")
        super()._update_seen()
        if self.seen_t.get("head") != before:
            self.max_cam_rate_at_detection = max(self.max_cam_rate_at_detection, rate)


def _scan(r, **cfg):
    res = Result()
    gen = scan(Ctx(r, PickupConfig(**cfg), res))
    t0 = r.t
    try:
        while True:
            next(gen)
            r._step()
    except StopIteration as e:
        return e.value, r.t - t0, res


def _at(deg, dist=1.4, z=0.88):
    a = math.radians(deg)
    return (dist * math.cos(a), dist * math.sin(a), z)


@pytest.mark.parametrize("deg", [0, 45, 90, 112, 135, 180, -135, -90, -45])
def test_the_scan_finds_the_bottle_in_any_direction_without_turning(deg):
    r = RealisticRobot(_at(deg))
    spot, t, res = _scan(r)
    assert spot is not None, res.log
    assert np.linalg.norm(spot[:2] - np.array(_at(deg)[:2])) < 0.03
    assert r.base_moves == [] and t < 45, t
    assert r.max_cam_rate_at_detection <= BLUR             # it only used still frames


def test_giving_up_with_nothing_there_takes_under_80_s():
    r = RealisticRobot((1.0, 0.2, 0.88), visible=False)
    spot, t, res = _scan(r)
    assert spot is None and "RESCAN" in [n for n, _ in res.log]
    assert t < 80, t                                     # 22 still looks + the moves between them


class Extra(RealisticRobot):
    """Extra head measurements the localizer would report: `extra` = [(odom xyz, every k-th frame)]
    whenever the head points within the view of them."""
    extra = ()

    def _update_seen(self):
        super()._update_seen()
        if getattr(self, "_blurred_now", False):
            return
        for k, (pw, every) in enumerate(self.extra):
            pb = self.to_base(pw)
            d = (math.atan2(pb[1], pb[0]) - self.j["head_pan"] + math.pi) % (2 * math.pi) - math.pi
            self._n = getattr(self, "_n", 0) + 1
            if abs(d) < self.head_fov and self._n % every == 0:
                self.meas = getattr(self, "meas", []) + [(self.t, pb)]


def test_one_off_false_detections_lose_to_the_bottle():
    # a green thing on a shelf seen now and then, before the head gets to the bottle
    r = Extra(_at(-120))
    r.extra = [(np.array([1.2, 0.8, 1.0]), 7), (np.array([-0.5, 1.4, 0.7]), 9)]
    spot, _, res = _scan(r)
    assert spot is not None and np.linalg.norm(spot[:2] - np.array(_at(-120)[:2])) < 0.03, res.log


def test_detections_on_the_floor_and_the_robot_are_ignored():
    r = Extra((1.0, 0.2, 0.88), visible=False)
    r.extra = [(np.array([0.9, 0.4, 0.10]), 1),          # the floor
               (np.array([-0.08, 0.0, 0.95]), 1),        # the robot's own mast
               (np.array([1.5, -0.5, 1.60]), 1)]         # too high for a table
    spot, _, res = _scan(r)
    assert spot is None, res.log


class Flaky(RealisticRobot):
    """A far bottle the detector catches on only one frame in `every`."""
    every = 6

    def _update_seen(self):
        before = len(getattr(self, "meas", []))
        super()._update_seen()
        m = getattr(self, "meas", [])
        if len(m) > before:
            self._k = getattr(self, "_k", 0) + 1
            if self._k % self.every:
                self.meas = m[:before]


def test_a_far_bottle_seen_on_few_frames_is_found_on_the_slower_sweep():
    r = Flaky(_at(30, dist=2.5))
    spot, _, res = _scan(r)
    assert spot is not None, res.log
    assert np.linalg.norm(spot[:2] - np.array(_at(30, dist=2.5)[:2])) < 0.05


# ---- the table's edge from the head's obstacle map

def _table_grid(center, yaw, size=(0.6, 1.2), clutter=()):
    """A table top (cells at 0.74 m) turned by yaw, its near (-x) edge toward the robot at (0, 0)."""
    g = LocalMap(center=(1.0, 0.0))
    R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    xs, ys = np.meshgrid(np.arange(-size[0] / 2, size[0] / 2, 0.02), np.arange(-size[1] / 2, size[1] / 2, 0.02))
    xy = np.stack([xs.ravel(), ys.ravel()], 1) @ R.T + np.asarray(center)
    pts = np.concatenate([xy, np.full((len(xy), 1), 0.74)], 1)
    for _ in range(3):
        g.add_points(pts)
        for c in clutter:
            g.add_points(np.array([[c[0], c[1], 0.45]]))
    return g, R


@pytest.mark.parametrize("yaw_deg", [0, 15, -25])
def test_the_edge_fit_finds_the_near_edge_and_how_far_in_the_bottle_is(yaw_deg):
    yaw = math.radians(yaw_deg)
    c = np.array([1.8, 0.2])
    g, R = _table_grid(c, yaw)
    b = c + R @ np.array([-0.3 + 0.12, 0.1])            # 12 cm in from the near edge
    n, depth = table_edge(g, b, (0.0, 0.0))
    assert n is not None
    assert math.degrees(abs(math.atan2(n[1], n[0]) - (yaw + math.pi) + math.pi) % (2 * math.pi) - math.pi) < 3
    assert depth == pytest.approx(0.12, abs=0.03)


def test_a_chair_in_front_of_the_table_doesnt_bend_the_edge():
    c = np.array([1.8, 0.0])
    chair = [(1.35, y) for y in np.arange(-0.15, 0.0, 0.04)]
    g, R = _table_grid(c, 0.0, clutter=chair)
    n, depth = table_edge(g, c + np.array([-0.3 + 0.10, 0.0]), (0.0, 0.0))
    assert n is not None and abs(math.degrees(math.atan2(n[1], n[0]))) > 177
    assert depth == pytest.approx(0.10, abs=0.03)


def test_no_table_on_the_map_gives_no_edge():
    g = LocalMap(center=(1.0, 0.0))
    assert table_edge(g, (1.6, 0.0, 0.88), (0.0, 0.0)) == (None, None)


class FlakyWithGhost(Flaky):
    """A far bottle seen on 1 frame in 8, and something else that flickers on 1 frame in 25."""
    every = 8
    ghost = np.array([0.4, 1.6, 0.9])

    def _update_seen(self):
        super()._update_seen()
        pb = self.to_base(self.ghost)
        d = (math.atan2(pb[1], pb[0]) - self.j["head_pan"] + math.pi) % (2 * math.pi) - math.pi
        self._g = getattr(self, "_g", 0) + 1
        if abs(d) < self.head_fov and self._g % 25 == 0:
            self.meas = getattr(self, "meas", []) + [(self.t, pb)]


def test_a_weak_bottle_isnt_dropped_and_beats_a_weaker_flicker():
    b = _at(-60, dist=2.4)
    r = FlakyWithGhost(b)
    spot, _, res = _scan(r)
    assert spot is not None, res.log
    assert np.linalg.norm(spot[:2] - np.array(b[:2])) < 0.05, res.log
    names = [n for n, _ in res.log]
    assert "CHECK" in names                                   # chosen after a centred look, not on the sweep


def test_a_bottle_caught_on_only_a_few_frames_gets_a_longer_look():
    # the look stretches while hits keep coming: more than the bare 0.8 s per view
    r = Flaky(_at(20, dist=2.5))
    r.every = 10
    spot, t, res = _scan(r)
    assert spot is not None, res.log
    # seen on enough frames over the sweep, and nothing else: taken from the sweep (no centred
    # look, no second sweep)
    names = [n for n, _ in res.log]
    assert any(n == "FOUND" and "views in the sweep" in s for n, s in res.log), res.log
    assert "CHECK" not in names and "RESCAN" not in names


def test_the_robots_own_gripper_is_never_the_bottle():
    # robot 3061, 2026-12-08: in the travel pose (wrist straight, arm in) the head's detector saw
    # the open gripper at the grasp point, 1.05 m up, every time it looked to the arm side
    from water_bottle_robot.manipulation.handoff_controller import Kinematics
    k = Kinematics()
    r = Extra(_at(150), visible=True)
    r.j["arm"], r.j["wrist_yaw"] = 0.0, 0.0
    gripper = r._R() @ np.array([k.gx - 0.005, k.gy0 - 0.015, 1.05])     # where the robot saw it (odom)
    r.extra = [(gripper, 1)]
    spot, _, res = _scan(r)
    assert spot is not None and np.linalg.norm(spot[:2] - np.array(_at(150)[:2])) < 0.03, res.log


class MarkerEyes(Extra):
    """The head also reads the bottle's markers (head_markers): every `marker_every`-th frame the
    real bottle is in view and within `marker_range` m. The `extra` points (green things) never
    have markers."""
    marker_every, marker_range = 3, 1.2

    def marker_cameras(self):
        return ("head_markers", "gripper")

    def camera_points(self, camera, since):
        if camera == "head_markers":
            return [z for t, z in getattr(self, "mmeas", []) if t > since]
        return super().camera_points(camera, since)

    def _update_seen(self):
        before = self.seen_t.get("head")
        super()._update_seen()
        pb = self.to_base(self.bottle_w)
        if self.seen_t.get("head") != before and np.hypot(pb[0], pb[1]) < self.marker_range:
            self._m = getattr(self, "_m", 0) + 1
            if self._m % self.marker_every == 0:
                self.mmeas = getattr(self, "mmeas", []) + [(self.t, pb.copy())]


def test_markers_pick_the_bottle_over_a_closer_green_thing():
    # a green blob 0.8 m away, on every frame (like the stowed gripper on robot 3061), and the real
    # bottle 1.1 m away, seen less often: the markers decide
    b = _at(-60, dist=1.1)
    r = MarkerEyes(b)
    r.extra = [(np.array(_at(60, dist=0.8)), 1)]
    spot, _, res = _scan(r)
    assert spot is not None, res.log
    assert np.linalg.norm(spot[:2] - np.array(b[:2])) < 0.05, res.log
    assert any(n == "UNCONFIRMED" for n, _ in res.log), res.log
    assert any(n == "FOUND" and "markers confirm" in s for n, s in res.log), res.log


def test_a_bottle_whose_markers_cant_be_read_is_still_found():
    # nothing else around: no markers on the only spot (side-on, glare) doesn't lose the bottle
    b = _at(30, dist=1.0)
    r = MarkerEyes(b)
    r.marker_every = 10 ** 9
    spot, _, res = _scan(r)
    assert spot is not None and np.linalg.norm(spot[:2] - np.array(b[:2])) < 0.05, res.log
    assert any(n == "FOUND" and "NO markers" in s for n, s in res.log), res.log


def test_a_far_bottle_needs_no_marker_look():
    b = _at(-30, dist=2.0)
    r = MarkerEyes(b)
    spot, t, res = _scan(r)
    assert spot is not None and np.linalg.norm(spot[:2] - np.array(b[:2])) < 0.05, res.log
    assert any(n == "FOUND" and "too far" in s for n, s in res.log), res.log
    assert not any(n == "UNCONFIRMED" for n, _ in res.log)
