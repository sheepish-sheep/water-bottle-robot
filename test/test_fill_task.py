"""fill_task.fill against a mock fountain: a bottle fills (weight rises) only when its mouth is
actually under the spout; otherwise a stream may be visible but no water goes in. Exercises
present, confirm, the search that catches the stream, filling to full, stalls, and retract."""
import math

from water_bottle_robot.manipulation.fill_task import FillConfig, _Clock, _candidates, fill


class FountainRobot:
    """A held bottle at a docked fountain. The mouth's position = (base x along the wall, arm =
    toward the wall) + the lift for height. Water goes IN (weight rises) only when the mouth is
    within `catch` of the spout axis and high enough; a stream is 'visible' whenever the fountain
    is running (mouth roughly in the sensor zone), whether or not it's landing in the mouth."""

    dt = 0.05

    senses_holding = True

    def __init__(self, spout=(0.0, 0.10), catch=0.012, sensor=0.08, flow=4.0, holding=True,
                 drops_at=None, stream_sensor=True, spout_depth=0.25, invert_effort=False, can_sense=True,
                 spill_at=None):
        # start docked: mouth 3 cm below the spout, on the spout axis in x, arm a bit short in depth
        self.j = {"lift": spout[1] - 0.03, "arm": 0.20}
        self.base_x = 0.0
        self.spout_x, self.spout_h = 0.0, spout[1]     # spout axis (along wall), spout height
        self.spout_depth = spout_depth                 # arm extension that puts the mouth at the spout
        self.invert_effort = invert_effort             # some arms: fuller bottle => SMALLER effort
        self.senses_holding = can_sense                # False: bendy fingers, can't tell (assume held)
        self.catch, self.sensor, self.flow = catch, sensor, flow
        self.t = 0.0
        self.water = 0.0           # effort units of water in the bottle
        self.empty_effort = 5.0
        self.holding = holding
        self.drops_at = drops_at   # t to let go of the bottle (to test the drop path)
        self.spill_at = spill_at   # t the bottle slips/pours: water resets and stops rising
        self.stream_sensor = stream_sensor
        self.targets = {}
        self.base_target = self.base_x

    # --- geometry: where the mouth is, relative to the spout ---
    def _mouth(self):
        return (self.base_x - self.spout_x, self.j["arm"] - self.spout_depth, self.j["lift"])

    def _running(self):      # the hands-free sensor sees a bottle in the alcove
        dx, dd, h = self._mouth()
        return abs(dx) < self.sensor and abs(dd) < self.sensor and h > self.spout_h - 0.06

    def _going_in(self):     # water actually lands in the mouth
        dx, dd, h = self._mouth()
        return self._running() and math.hypot(dx, dd) < self.catch and h > self.spout_h - 0.05

    # --- robot interface ---
    def now(self):
        return self.t

    def joint(self, name):
        return self.j[name]

    def move(self, joint, target, speed):
        self.targets[joint] = float(target)

    def translate_base(self, dx, speed):
        self.base_target = self.base_x + float(dx)

    def base_pose(self):
        return (self.base_x, 0.0, 0.0)

    def lift_effort(self):
        return self.empty_effort + (-self.water if self.invert_effort else self.water)

    def gripper_holding(self):
        return self.holding

    def stream_visible(self):
        return (self._running() if self.stream_sensor else None)

    def _step(self):
        self.t += self.dt
        for k, tgt in self.targets.items():
            self.j[k] = tgt                          # instant moves (no joint dynamics here)
        self.base_x = self.base_target
        if self.drops_at is not None and self.t >= self.drops_at:
            self.holding = False
        if self.spill_at is not None and self.t >= self.spill_at:
            self.water = 0.0                         # poured out / slipped
        elif self._going_in():
            self.water += self.flow * self.dt
            self.water = min(self.water, 10.0)       # a full bottle

    def _waitgen(self, ticks):
        for _ in range(max(1, ticks)):
            self._step()
            yield

    def wait_motion(self, timeout=15.0):
        yield from self._waitgen(2)
        return True

    def wait(self, seconds):
        yield from self._waitgen(int(seconds / self.dt))


def drive(robot, cfg=None, max_ticks=200000):
    from water_bottle_robot.manipulation.handoff_controller import Result
    res = Result()
    gen = fill(robot, cfg or FillConfig(full_delta=8.0), res)
    for i, _ in enumerate(gen):
        robot._step()
        assert i < max_ticks, res.log[-12:]
    return res


def names(res):
    return [n for n, _ in res.log]


def test_fills_when_already_aligned():
    r = FountainRobot()                              # docked dead-on the spout axis
    res = drive(r)
    assert res.ok, res.log
    assert "PRESENT" in names(res) and "FILL" in names(res) and "RETRACT" in names(res)
    assert "ADJUST" not in names(res)                # no search needed
    assert r.water >= 8.0 * 0.9                      # filled to the stop target
    assert abs(r.j["arm"] - 0.20) < 1e-6 and abs(r.j["lift"] - 0.40) < 1e-6   # back to travel pose


def test_searches_to_catch_the_stream_when_offset():
    # mouth starts 1.5 cm off the spout axis along the wall: flow is visible but misses the mouth
    r = FountainRobot()
    r.base_x = r.base_target = 0.015
    res = drive(r)
    assert res.ok, res.log
    assert "ADJUST" in names(res)                    # had to search
    assert r.water >= 8.0 * 0.9
    assert abs(r.base_x) < r.catch + 1e-9            # ended on the spout axis


def test_distinguishes_flowing_from_going_in():
    # far enough off that the sensor still runs the fountain (stream visible) but water misses the
    # mouth and, crucially, out of search range -> it must report "couldn't get water in", not "ok"
    r = FountainRobot(sensor=0.08)
    r.base_x = r.base_target = 0.07                  # inside sensor zone, outside catch + search extent
    res = drive(r, FillConfig(full_delta=8.0, search_extent=0.02))
    assert r.stream_visible() in (True, False)       # sensor had an opinion
    assert not res.ok and "couldn't get water" in res.reason
    assert "ADJUST" in names(res)                    # it tried
    assert r.water < 1.0                             # never actually filled


def test_stops_before_the_brim():
    # the mock bottle overflows at 10 (its 'brim'); the stop target is below it. The fill must stop
    # near the target, not run on to the brim.
    r = FountainRobot(flow=4.0)
    res = drive(r, FillConfig(full_delta=6.0, stop_fraction=0.9))
    assert res.ok, res.reason
    assert r.water < 10.0            # never reached the brim (overflow)
    assert r.water >= 6.0 * 0.9      # but did fill to about the target


def test_dry_run_does_not_wait_for_water():
    r = FountainRobot(flow=0.0)                       # no water at all
    res = drive(r, FillConfig(dry_run=True))
    assert res.ok and "dry run" in res.reason
    assert "DRYRUN" in names(res) and "FILL" not in names(res)
    assert r.water == 0.0
    assert abs(r.j["arm"] - 0.20) < 1e-6              # still retracted to travel pose


def test_fails_cleanly_if_not_holding_a_bottle():
    r = FountainRobot(holding=False)                 # nothing in the gripper
    res = drive(r)
    assert not res.ok and "nothing to fill" in res.reason
    assert names(res) == []                          # bailed before presenting (never moved)


def test_dropped_mid_fill_is_caught():
    r = FountainRobot(drops_at=0.5)                  # lets go shortly after presenting
    res = drive(r)
    assert not res.ok and "dropped" in res.reason


def test_weight_only_when_the_camera_cant_tell():
    r = FountainRobot(stream_sensor=False)           # stream_visible() returns None
    assert r.stream_visible() is None
    res = drive(r)
    assert res.ok and r.water >= 8.0 * 0.9           # still fills, on weight alone


def test_search_candidates_cover_the_extent_without_repeats():
    cfg = FillConfig(search_step=0.005, search_extent=0.015)
    cand = _candidates(cfg)
    assert (0.0, 0.0) not in cand
    assert len(cand) == len(set(cand))               # no repeats
    assert any(abs(db - 0.015) < 1e-9 for db, _ in cand)   # reaches the extent along the wall
    assert all(abs(db) <= 0.015 + 1e-9 and abs(da) <= 0.015 + 1e-9 for db, da in cand)


def test_present_only_checks_the_pose_without_filling():
    r = FountainRobot()
    res = drive(r, FillConfig(present_only=True, present_hold=2.0))
    assert res.ok and "present-only" in res.reason
    assert "PRESENT_ONLY" in names(res)
    assert "CONFIRM" not in names(res) and "FILL" not in names(res)   # never tried to fill
    assert abs(r.j["arm"] - 0.20) < 1e-6 and abs(r.j["lift"] - 0.40) < 1e-6   # backed out to travel pose


def test_arm_only_search_catches_a_depth_offset_without_moving_the_base():
    # the presented mouth is 2 cm short in DEPTH (arm), on the spout axis sideways. With use_base
    # off, the search extends only the arm (toward the wall) and must not jog the base.
    r = FountainRobot(spout_depth=0.27)            # present -> arm 0.25, so dd = -0.02 (outside catch)
    res = drive(r, FillConfig(full_delta=8.0, use_base=False))
    assert res.ok, res.reason
    assert "ADJUST" in names(res)
    assert r.base_x == 0.0                         # the base never moved (arm-only search)
    assert r.water >= 8.0 * 0.9                    # the arm search caught the stream and filled


def test_fills_when_a_fuller_bottle_reads_as_smaller_effort():
    r = FountainRobot(invert_effort=True)          # lift effort DROPS as water is added
    res = drive(r, FillConfig(full_delta=8.0, effort_sign=-1.0))
    assert res.ok and r.water >= 8.0 * 0.9         # effort_sign -1 makes the weight read positive


def test_assumes_held_when_the_gripper_cant_sense_it():
    # bendy fingers: senses_holding False and gripper_holding() reads False, but the bottle IS there
    r = FountainRobot(holding=False, can_sense=False)
    assert r.senses_holding is False and r.gripper_holding() is False
    res = drive(r)
    assert res.ok and r.water >= 8.0 * 0.9         # didn't bail on the unreadable gripper; filled


def test_arm_only_candidates_leave_the_base_alone():
    cfg = FillConfig(search_step=0.005, search_extent=0.02, use_base=False)
    cand = _candidates(cfg)
    assert cand and all(db == 0.0 for db, _ in cand)     # only the arm axis
    assert any(abs(da - 0.02) < 1e-9 for _, da in cand)  # reaches the extent


def test_fill_ros_module_imports_and_exposes_main():
    # guards the imports and the console entry point (water_bottle_robot fill_ros)
    import importlib
    m = importlib.import_module("water_bottle_robot.manipulation.fill_ros")
    assert callable(m.main)


class _EffortSeq:
    """A minimal robot whose lift_effort plays back a fixed sequence -- for unit-testing the clock."""
    senses_holding = True

    def __init__(self, vals):
        self.vals, self.i = vals, 0

    def lift_effort(self):
        v = self.vals[min(self.i, len(self.vals) - 1)]
        self.i += 1
        return v

    def stream_visible(self):
        return None


def test_median_rejects_a_single_effort_spike():
    # real lift effort is noisy; one bad sample must not read as the bottle suddenly full
    clk = _Clock(_EffortSeq([0, 0, 0, 0, 50, 0, 0, 0, 0]), FillConfig(smooth_samples=5))
    readings = [clk.weight() for _ in range(8)]
    assert max(readings) < 10        # the lone 50 spike never comes through (raw would give 50)


def test_wrong_effort_sign_is_detected_and_reported():
    # the bottle really fills (effort rises), but the operator passed the flipped --effort-sign.
    # It must say so, not wander the ADJUST search while water runs.
    r = FountainRobot(flow=4.0)
    res = drive(r, FillConfig(full_delta=8.0, effort_sign=-1.0))
    assert not res.ok
    assert "effort-sign" in res.reason
    assert "ABORT" in names(res) and "FILL" not in names(res)


def test_bottle_slip_or_pour_mid_fill_aborts_and_retracts():
    r = FountainRobot(flow=4.0, spill_at=2.0)         # fills, then pours out at t=2 s
    res = drive(r, FillConfig(full_delta=10.0))       # slip_drop defaults to 5
    assert not res.ok and "slip" in res.reason
    assert "RETRACT" in names(res)                    # backed out even though it aborted
    assert abs(r.j["arm"] - 0.20) < 1e-6              # arm not left in the basin


def test_slip_drop_and_wrong_sign_scale_with_full_delta():
    cfg = FillConfig(full_delta=12.0)
    assert cfg.slip_drop == 6.0 and cfg.wrong_sign_delta == 6.0
