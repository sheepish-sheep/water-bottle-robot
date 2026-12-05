"""
Search strategies on a fake robot with realistic timing: the head and the base move at their
real speeds, the head camera is ~0.73 rad wide, and it can't detect while the camera turns
faster than 0.2 rad/s in the world (motion blur at 15 Hz: what the research and the robot showed).
"""
import math

import numpy as np
import pytest

from test_pickup_task import FakeRobot, _search_time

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


AROUND = [0, 50, 100, 120, 140, 180, -140, -100, -50]   # deg, bottle direction from the robot's front
GAP = 120          # deg: behind-left, where the head can't point (its pan limits): needs a body turn


def _at(deg, dist=1.2):
    a = math.radians(deg)
    return (dist * math.cos(a), dist * math.sin(a), 0.88)


@pytest.mark.parametrize("deg", AROUND)
def test_look_finds_the_bottle_all_around(deg):
    r = RealisticRobot(_at(deg))
    found, t, res = _search_time(r, "look")
    assert found, res.log[-4:]
    assert t < 20.0, (deg, t)          # the slow, smooth head (0.8 rad/s, 0.6 s looks): ~18 s worst
    pans = np.array(r.pans)
    assert pans.min() >= -4.04 and pans.max() <= 1.73          # never past the head's cable limits
    assert r.max_cam_rate_at_detection <= BLUR


def test_look_is_much_faster_than_yesterdays_sweep():
    look = [_search_time(RealisticRobot(_at(d)), "look")[1] for d in AROUND]
    sweep = [_search_time(RealisticRobot(_at(d)), "sweep")[1] for d in AROUND]
    print("look", np.round(look, 1), "sweep", np.round(sweep, 1))
    assert np.mean(look) < 0.6 * np.mean(sweep), (np.mean(look), np.mean(sweep))
    assert max(look) < max(sweep)


def test_the_body_turns_with_the_gaze_held_for_the_back():
    # the optional gaze-held turn: found, turned by velocity, stopped -- and a half turn ENDS (it
    # used to spin 540 deg: the wrapped yaw difference flipped sign at 180 deg)
    r = RealisticRobot(_at(GAP))
    found, t, res = _search_time(r, "look", body_turn="stabilized")
    assert found and any(n == "SEARCH_TURN" and "gaze held" in s for n, s in res.log)
    assert r.velocity_drives >= 1 and r.vel == (0.0, 0.0)       # turned by velocity, and stopped
    assert abs(r.pose[2]) <= math.pi + 0.1, r.pose[2]


def test_by_default_it_turns_then_glances():
    r = RealisticRobot(_at(GAP))
    found, t, res = _search_time(r, "look")
    assert found and [m for m in r.base_moves if m[0] == "turn"]
    assert any(n == "SEARCH_TURN" and "then a glance" in s for n, s in res.log)


def test_look_gives_up_cleanly_and_stops_the_base():
    r = RealisticRobot(_at(90), visible=False)
    found, t, res = _search_time(r, "look")
    assert not found and r.vel == (0.0, 0.0) and t < 40


class FlakyRobot(RealisticRobot):
    """A far bottle the detector catches on only some frames: one every ~0.6 s (the sim's 5 Hz
    head detector with the collar detector at 1.6 m did this, and the sighting was rejected)."""
    every = 0.6

    def _update_seen(self):
        if self.t - getattr(self, "_last_hit", -9.0) < self.every:
            return
        before = getattr(self, "hits", 0)
        super()._update_seen()
        if getattr(self, "hits", 0) != before:
            self._last_hit = self.t


def test_a_bottle_seen_on_few_frames_is_still_confirmed():
    r = FlakyRobot(_at(50, dist=1.6))
    found, t, res = _search_time(r, "look")
    assert found and not any(n == "REJECT" for n, _ in res.log), res.log


def test_the_head_agreeing_with_a_gripper_camera_sighting_confirms_it():
    # the gripper camera (looking sideways with the wrist straight) just saw it; the head catches
    # it only once a second: too few for the head alone, but two cameras at one spot is enough
    r = FlakyRobot(_at(30, dist=1.8))
    r.every = 1.0
    r.seen_t["gripper"], r.hits = 0.0, 1
    found, t, res = _search_time(r, "look")
    assert found and not any(n == "REJECT" for n, _ in res.log), res.log
    assert t < 3.0


def _person_map(*spots, r=0.15):
    """An obstacle map with a column (default person-sized: 0.3 m square, up to 1.7 m) at each spot (odom)."""
    from water_bottle_robot.perception.occupancy import LocalMap
    g = LocalMap(center=(0.0, 0.0))
    for x, y in spots:
        xs, ys, zs = np.meshgrid(np.arange(x - r, x + r, 0.02), np.arange(y - r, y + r, 0.02),
                                 np.arange(0.1, 1.7, 0.05))
        for _ in range(3):
            g.add_points(np.stack([xs.ravel(), ys.ravel(), zs.ravel()], 1))
    return g


class MappedRobot(RealisticRobot):
    """obstacle_map() is `grid`; once the head has looked at a spot in `leaves`, that obstacle is
    gone from later maps (a person who stepped away, cleared by seeing the floor)."""

    def __init__(self, bottle, stays=(), leaves=(), **kw):
        super().__init__(bottle, **kw)
        self.stays, self.leaves, self.looked = list(stays), list(leaves), set()

    def look_at(self, point_base, speed=1.0):
        super().look_at(point_base, speed)
        pw = self._R() @ np.asarray(point_base, float) + np.array([self.pose[0], self.pose[1], 0.0])
        for k, (x, y) in enumerate(self.leaves):
            if math.hypot(pw[0] - x, pw[1] - y) < 0.3:
                self.looked.add(k)

    def obstacle_map(self):
        return _person_map(*(self.stays + [p for k, p in enumerate(self.leaves) if k not in self.looked]))


def test_someone_who_has_left_doesnt_stop_the_turn():
    # the robot saw someone 0.5 m behind-left earlier (on the robot: every turn skipped). It looks
    # there, the spot is clear now, and it turns and finds the bottle in the head's gap.
    r = MappedRobot(_at(GAP), leaves=[(-0.3, 0.45)])
    found, t, res = _search_time(r, "look")
    names = [n for n, _ in res.log]
    assert found and "TURN_CHECK" in names and "NO_TURN" not in names, res.log


def test_an_obstacle_on_one_side_turns_the_other_way():
    # behind-right: turning clockwise would swing the gripper into it, anticlockwise is clear
    r = MappedRobot(_at(GAP), stays=[(-0.5, -0.45)])
    found, t, res = _search_time(r, "look")
    assert found and "NO_TURN" not in [n for n, _ in res.log], res.log
    turns = [m[1] for m in r.base_moves if m[0] == "turn"]
    assert r.velocity_drives >= 1 or (turns and turns[0] > 0)


def test_boxed_in_it_says_where_and_keeps_the_head_search():
    r = MappedRobot(_at(GAP), stays=[(-0.3, 0.45), (-0.3, -0.5), (0.35, 0.0)])
    found, t, res = _search_time(r, "look")
    no = [s for n, s in res.log if n == "NO_TURN"]
    assert not found and no and "base frame" in no[0] and r.vel == (0.0, 0.0)


class BurstRobot(RealisticRobot):
    """A bottle ~3 m away the detector catches in a short burst, then loses (seen on the robot:
    2-3 more sightings, then nothing for over a second)."""
    burst = 4                       # head detections in all (the first sighting + 3 more)...
    every = 0.3                     # ...at most one per 0.3 s (a flickery detector at ~4 fps)

    def _update_seen(self):
        if getattr(self, "hits_burst", 0) >= self.burst or self.t - getattr(self, "_last_hit", -9.0) < self.every:
            self._seen_at = self.t
            return
        before = getattr(self, "hits", 0)
        super()._update_seen()
        if getattr(self, "hits", 0) != before:
            self.hits_burst = getattr(self, "hits_burst", 0) + 1
            self._last_hit = self.t


def test_a_far_bottle_seen_in_one_short_burst_is_confirmed():
    r = BurstRobot(_at(-36, dist=2.9))
    found, t, res = _search_time(r, "look")
    assert found and not any(n == "REJECT" for n, _ in res.log), res.log


class EdgeBiasRobot(RealisticRobot):
    """The estimate from a frame with the bottle near the edge of the view is 18 cm low (on the
    robot: the first sighting, mid-jump, at z 0.53 vs 0.71 once the head was on it)."""

    def bottle(self):
        v = super().bottle()
        if v is None:
            return v
        if abs(math.atan2(v.position[1], v.position[0]) - self.j["head_pan"]) > 0.15:
            v.position = v.position + np.array([0.0, 0.0, -0.18])
        return v


def test_a_first_sighting_at_the_edge_of_the_view_isnt_held_against_the_bottle():
    r = EdgeBiasRobot(_at(-30, dist=1.3))
    found, t, res = _search_time(r, "look")
    assert found and not any(n == "REJECT" for n, _ in res.log), res.log


class DropoutRobot(RealisticRobot):
    """The localizer reports nothing for a moment right after the search confirms (on the robot
    this crashed the run at FOUND)."""

    def bottle(self):
        import inspect
        if any(f.function == "_found" for f in inspect.stack()[1:3]):
            return None
        return super().bottle()


def test_a_dropout_right_after_confirming_doesnt_crash():
    r = DropoutRobot(_at(40))
    found, t, res = _search_time(r, "look")
    assert found and any(n == "FOUND" and "base frame" in s for n, s in res.log)


def test_the_search_starts_with_the_head_straight_ahead():
    # robot 3061: a run left the head at pan -2.89, tilt -1.19 (looking down at the robot); the
    # next search began by "looking where the head points". Now it faces forward first.
    r = RealisticRobot(_at(0))
    r.j["head_pan"], r.j["head_tilt"] = -2.89, -1.19
    found, t, res = _search_time(r, "look")
    assert found and t < 4.0, (t, res.log)
    assert any(n == "FOUND" and "straight ahead" in s for n, s in res.log)
    assert r.j["head_tilt"] == pytest.approx(-0.45, abs=0.06)


def test_the_arm_side_is_searched_without_turning_the_base():
    # the head's window is the ~190 deg on the arm's side (right): a bottle there needs no turn,
    # one on the left does
    for deg in (-30, -90, -150):
        r = RealisticRobot(_at(deg))
        found, t, res = _search_time(r, "look")
        assert found and not [m for m in r.base_moves if m[0] == "turn"], (deg, res.log)
    r = RealisticRobot(_at(90))
    found, t, res = _search_time(r, "look")
    assert found and [m for m in r.base_moves if m[0] == "turn"], res.log


def test_boxed_in_the_head_covers_the_rest_of_its_range_and_says_what_blocks():
    # robot 3061, 2026-12-05: every turn was refused and the log named only the 3 nearest cells
    # (none of which blocked the far direction). Now each direction's blocker is logged, and the
    # head still looks at the side the base couldn't turn to (front-left here)
    r = MappedRobot(_at(60), stays=[(-0.3, 0.45), (-0.3, -0.5), (0.35, 0.0)])
    found, t, res = _search_time(r, "look")
    assert found and any(n == "FOUND" and "head only" in s for n, s in res.log), res.log
    blocked = [s for n, s in res.log if n == "TURN_BLOCKED"]
    assert blocked and "left" in blocked[0] and "right" in blocked[0] and blocked[0].count("stopped by") == 2
    assert "nothing found" not in blocked[0], blocked[0]


class TiltLog(MappedRobot):
    def move(self, joint, target, speed):
        super().move(joint, target, speed)
        if joint == "head_tilt":
            self.tilt_cmds = getattr(self, "tilt_cmds", []) + [float(target)]

    def look_at(self, point_base, speed=1.0):
        super().look_at(point_base, speed)
        p = np.asarray(point_base, float)
        self.tilt_cmds = getattr(self, "tilt_cmds", []) + [math.atan2(p[2] - 1.25, math.hypot(p[0], p[1]))]


@pytest.mark.parametrize("deg", [0, -90, 90, 180])
def test_the_search_never_looks_down(deg):
    # robot 3061: looking down only found the robot and the floor next to it (false sightings).
    # A boxed-in run too (it used to look down at whatever blocked the turn)
    for stays in ((), [(-0.3, 0.45), (-0.3, -0.5), (0.35, 0.0)]):
        r = TiltLog(_at(deg, dist=0.9), stays=stays)
        r.j["head_tilt"] = -1.2                       # left looking down by an earlier run
        _search_time(r, "look")
        assert min(r.tilt_cmds) >= -0.6 - 1e-6, (deg, min(r.tilt_cmds))


def test_specks_at_the_robots_own_corner_dont_block_the_turn():
    # robot 3061: cells at the base's back-right corner (-0.30, -0.21) -- the robot itself, just
    # outside the self-erase disk -- refused every turn both ways
    r = MappedRobot(_at(90), stays=[(-0.30, -0.21)])
    r.obstacle_map = lambda: _person_map((-0.30, -0.21), r=0.03)
    found, t, res = _search_time(r, "look")
    names = [n for n, _ in res.log]
    assert found and "NO_TURN" not in names, res.log


def test_the_localizer_erases_the_whole_base_corners_included():
    from water_bottle_robot.perception.occupancy import FOOTPRINT
    g = _person_map((-0.30, -0.26), (0.0, -0.28), (0.8, 0.0), r=0.02)
    g.clear_box(0.0, 0.0, 0.0, FOOTPRINT, 0.06)
    occ = g.occupied()
    cell = lambda x, y: occ[g.cell(x, y)]
    assert not cell(-0.30, -0.26) and not cell(0.0, -0.28)       # the corner and the side: gone
    assert cell(0.8, 0.0)                                        # a real obstacle 0.8 m ahead: kept


class DriftingTrackRobot(RealisticRobot):
    """The fused estimate is 0.25 m off at the instant the confirm takes its reference (the one
    sample with the head just stopped), right before and after; the head camera's own
    measurements are right throughout. Robot 3061: a sighting seen 18 more times in 1.4 s was
    rejected -- never within 12 cm of the reference."""

    def bottle(self):
        import inspect
        v = super().bottle()
        if v is None:
            return v
        caller = inspect.stack()[1]
        if caller.function == "_confirm":
            self._confirm_calls = getattr(self, "_confirm_calls", 0) + 1
            if self._confirm_calls == 2:          # 1: the first sighting, 2: the reference
                v.position = v.position + np.array([0.25, 0.0, 0.0])
        return v


def test_a_bottle_seen_every_frame_is_confirmed_though_the_reference_was_an_outlier():
    r = DriftingTrackRobot(_at(-60, dist=1.4))
    found, t, res = _search_time(r, "look")
    assert found and not any(n == "REJECT" for n, _ in res.log), res.log


def test_the_head_stays_locked_on_the_bottle_through_a_turn_it_cant_see_it_in():
    # robot 3061: the head followed the bottle only while it was reported; a turn slid it out of
    # view, the head stayed put, and the bottle was "lost while driving"
    from water_bottle_robot.manipulation.handoff_controller import Result
    from water_bottle_robot.manipulation.pickup_task import Ctx, PickupConfig
    r = RealisticRobot(_at(-90, dist=1.0))
    ctx = Ctx(r, PickupConfig(), Result())
    ctx.lock = np.array([0.0, -1.0, 0.85])          # where it was seen (odom)
    r.visible = False                                 # out of view / not reported from here on
    r.pose[2] = math.radians(-40)                     # the base turned 40 deg toward it
    ctx.aim()
    assert r.targets["head_pan"] == pytest.approx(math.radians(-50), abs=0.02)   # still on it


class LidarRobot(MappedRobot):
    """MappedRobot plus a base lidar: scan_points() is a ring of points around each of `lidar`
    (odom), as a live scan sees them."""

    def __init__(self, bottle, lidar=(), **kw):
        super().__init__(bottle, **kw)
        self.lidar = list(lidar)

    def scan_points(self):
        a = np.linspace(0, 2 * math.pi, 24, endpoint=False)
        pts = [np.stack([x + 0.12 * np.cos(a), y + 0.12 * np.sin(a)], 1) for x, y in self.lidar]
        return np.concatenate(pts) if pts else np.zeros((0, 2))


def test_the_lidar_overrules_stale_map_specks_behind_the_base():
    # robot 3061: the head's map had low specks 8-13 cm behind the base (where the mast hides the
    # view) and they stopped every turn; the lidar sees nothing there, so it turns
    specks = [(-0.36, -0.15), (-0.34, 0.19), (-0.41, -0.04)]
    r = LidarRobot(_at(90), lidar=[])
    r.obstacle_map = lambda: _person_map(*specks, r=0.02)
    found, t, res = _search_time(r, "look")
    names = [n for n, _ in res.log]
    assert found and "NO_TURN" not in names and "TURN_BLOCKED" not in names, res.log
    # ...while without a lidar the same map refuses the turn
    r2 = MappedRobot(_at(90))
    r2.obstacle_map = lambda: _person_map(*specks, r=0.02)
    _, _, res2 = _search_time(r2, "look")
    assert "TURN_BLOCKED" in [n for n, _ in res2.log]


def test_a_real_obstacle_the_lidar_sees_still_stops_the_turn():
    r = LidarRobot(_at(120), lidar=[(-0.45, -0.30), (-0.45, 0.30), (0.40, 0.0)])
    r.obstacle_map = lambda: _person_map((5.0, 5.0), r=0.02)        # nothing near on the head's map
    found, t, res = _search_time(r, "look")
    blocked = [s for n, s in res.log if n == "TURN_BLOCKED"]
    assert blocked and "lidar" in blocked[0], res.log


def test_tall_obstacles_still_guard_the_gripper_when_the_lidar_is_clear():
    # the lidar's one plane at ~0.2 m can't see a shelf at arm height: the head's high layer can
    r = LidarRobot(_at(120), lidar=[])
    # a person-height column behind-right: clockwise would swing the stowed gripper into it
    r.obstacle_map = lambda: _person_map((-0.40, -0.45))
    found, t, res = _search_time(r, "look")
    turns = [m[1] for m in r.base_moves if m[0] == "turn"]
    assert turns and all(a > 0 for a in turns), (res.log, turns)    # anticlockwise only
    assert found


def test_with_the_map_blocked_the_lidar_decides_the_straight_drive():
    # robot 3061: the head's map showed no route to the bottle and the pickup gave up; now the
    # straight way is taken if the live lidar shows it clear (turning to face it, then the strip)
    from water_bottle_robot.manipulation.handoff_controller import Result
    from water_bottle_robot.manipulation.pickup_task import Ctx, PickupConfig, _straight_clear
    p, drive = np.array([1.2, -0.9, 0.88]), 0.8
    far = lambda: _person_map((5.0, 5.0), r=0.02)                    # noqa: E731
    clear = LidarRobot(tuple(p), lidar=[(-1.5, 1.5)])
    clear.obstacle_map = far
    assert _straight_clear(Ctx(clear, PickupConfig(), Result()), p, drive)
    in_the_way = LidarRobot(tuple(p), lidar=[(0.55, -0.42)])         # a chair leg on the way
    in_the_way.obstacle_map = far
    assert not _straight_clear(Ctx(in_the_way, PickupConfig(), Result()), p, drive)
    no_lidar = MappedRobot(tuple(p))
    no_lidar.obstacle_map = far
    assert not _straight_clear(Ctx(no_lidar, PickupConfig(), Result()), p, drive)


class VeryFlakyRobot(FlakyRobot):
    """A bottle ~1.9 m away the detector catches only every 1.5 s: longer than the confirm window,
    so the first sighting is rejected (the MuJoCo sim's trial 4: seen once, search over)."""
    every = 1.5


def test_a_far_bottle_rejected_once_is_found_by_the_second_look():
    r = VeryFlakyRobot(_at(-60, dist=1.9))
    found, t, res = _search_time(r, "look")
    names = [n for n, _ in res.log]
    assert found and "REJECT" in names and "SECOND_LOOK" in names, res.log
    assert any(n == "FOUND" and "second look" in s for n, s in res.log)


class OneOffRobot(RealisticRobot):
    """No bottle anywhere; the detector fires once on something at one spot and never again."""

    def __init__(self, **kw):
        super().__init__(_at(0, dist=9.0), visible=False, **kw)

    def bottle(self):
        from water_bottle_robot.manipulation.robot_api import BottleView
        if not getattr(self, "_fired", False) and abs(self.j["head_pan"] + 1.0) < 0.2:
            self._fired = True
            self._fake_until = self.t + 0.1
        if self.t < getattr(self, "_fake_until", -1.0):
            p = self.to_base(np.array([0.8, -1.2, 0.9]))
            return BottleView(p, np.eye(3) * 0.03 ** 2, 0.0, {"head": 0.0}, 1, self.gen)
        return None


def test_a_one_off_false_sighting_isnt_accepted_on_the_second_look():
    r = OneOffRobot()
    found, t, res = _search_time(r, "look")
    names = [n for n, _ in res.log]
    assert not found and "REJECT" in names and "SECOND_LOOK" in names, res.log
