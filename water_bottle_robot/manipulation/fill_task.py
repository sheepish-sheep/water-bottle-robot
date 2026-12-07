"""
Fill the bottle at the fountain, once the robot has docked with the bottle mouth under the spout.

Design and safety: docs/bottle_filling.md. This is the task LOGIC only (a generator, like
pickup_task.pickup), driven on the real robot by step_task and testable against a fake fountain.
It does NOT dock the robot (navigation/go_to_fountain + the docking in research_control_and_docking.md
Q2 do that) and it does NOT decide to run real water (gated by its caller / the instructor).

Phases: PRESENT -> CONFIRM -> (ADJUST) -> FILL -> RETRACT -> VERIFY.

The one idea the whole thing rests on: tell "water is flowing" apart from "water is going IN the
bottle". Flow is seen by the camera (robot.stream_visible()); going in is the bottle getting heavier
(robot.lift_effort() rising). A visible stream with no weight gain means the water is missing the
mouth and spilling, so the robot searches the mouth around the stream (ADJUST) instead of waiting.

What the task needs from the robot (PickupRobot):
  move(joint, target, speed)   lift (height) and arm (toward/away from the wall = the mouth's depth)
  translate_base(dx, speed)    along the wall (the robot is parked parallel to it) = the mouth's
                               sideways position; one of the two axes that move the mouth across the
                               vertical stream (the other is arm)
  joint(name)                  lift / arm, to move relative to the docked pose
  lift_effort()                WEIGH the water: the going-in / full / anti-spill signal
  gripper_holding()            the bottle is still held
  stream_visible()             True/False/None (None = can't tell) -- tells flow from no-flow when
                               the weight hasn't moved; the task works weight-only if it's None
  now()                        the robot's clock (s)
  wait_motion(), wait(s)       generators, one yield per control tick

Units: m, s, and the robot's own effort units. Pure Python; no ROS, no numpy.
"""
from collections import deque
from dataclasses import dataclass
from typing import Optional

from water_bottle_robot.manipulation.handoff_controller import Result


@dataclass
class FillConfig:
    # PRESENT: from the docked pose (mouth ~3 cm below the spout) into the alcove, under the spout.
    rise_to_spout: float = 0.03      # m: lift up so the mouth comes up under the spout
    present_depth: float = 0.05      # m: extra arm extension to put the mouth in the alcove
    present_speed: float = 0.03      # m/s: slow; don't bump the basin
    lift_speed: float = 0.03         # m/s
    arm_speed: float = 0.04          # m/s

    # Weighing the water. effort_sign makes a FULLER bottle read as a POSITIVE delta; measure it and
    # the full delta once on the robot (empty vs full lift effort at the carry pose) -- see the doc.
    effort_sign: float = 1.0
    full_delta: float = 8.0          # lift-effort change from empty to a full bottle (CALIBRATE)
    stop_fraction: float = 0.9       # finish at this fraction of full, so it doesn't overflow on retract
    rising_delta: float = 1.0        # effort gain within a window that counts as "water is going in"
    rising_window: float = 2.0       # s

    # CONFIRM / ADJUST: find the spot where water goes in.
    confirm_time: float = 4.0        # s to see the weight start rising before searching
    search_extent: float = 0.04      # m: half-range of the mouth search (each of the two axes)
    search_step: float = 0.005       # m per search step
    search_dwell: float = 1.2        # s to watch the weight at each search spot
    base_speed: float = 0.03         # m/s for the small along-wall jogs

    # FILL
    stall_time: float = 3.0          # s the weight may stay flat mid-fill before re-searching
    fill_timeout: float = 30.0       # s hard cap on the whole fill

    # RETRACT: back to the travel pose, bottle kept upright.
    carry_lift: float = 0.40         # m

    # robustness (real-arm effort is noisy and the sign/scale is only known after calibration)
    smooth_samples: int = 5          # median window over lift_effort -- rejects single-sample spikes
    wrong_sign_delta: Optional[float] = None   # raw effort move OPPOSITE to effort_sign that means the
                                               # sign is flipped (default 0.5*full_delta); abort, don't wander
    slip_drop: Optional[float] = None          # weight drop from its peak that means the bottle slipped or
                                               # poured out (default 0.5*full_delta); abort to a safe pose

    # staging / bring-up (default off)
    dry_run: bool = False            # go through the motions, never wait for real water/weight
    present_only: bool = False       # PRESENT, hold briefly, then RETRACT -- align the mouth, no fill
    present_hold: float = 3.0        # s to hold at the presented pose in present_only
    use_base: bool = True            # False: ADJUST searches with the arm only (no base jogs) -- safer first

    def __post_init__(self):
        if self.wrong_sign_delta is None:
            self.wrong_sign_delta = 0.5 * self.full_delta
        if self.slip_drop is None:
            self.slip_drop = 0.5 * self.full_delta


def _holding(robot):
    """Is the bottle held? On a robot that can't sense it (bendy fingers: senses_holding False),
    assume yes -- it was just carried here -- rather than bail on a gripper it can't read."""
    return (not getattr(robot, "senses_holding", True)) or robot.gripper_holding()


class _Clock:
    """Reads the bottle's weight from lift_effort, signed so a fuller bottle reads larger and taken
    relative to the empty-at-present baseline. Median-smoothed (real lift effort is noisy), tracks
    the running peak, and flags the two calibration/real-world failures: a flipped effort sign and
    the bottle slipping or pouring out."""

    def __init__(self, robot, cfg):
        self.robot, self.cfg = robot, cfg
        self.raw0 = robot.lift_effort()
        self.baseline = cfg.effort_sign * self.raw0
        self.buf = deque(maxlen=max(1, cfg.smooth_samples))
        self.peak = 0.0

    def weight(self):
        self.buf.append(self.cfg.effort_sign * self.robot.lift_effort() - self.baseline)
        w = sorted(self.buf)[len(self.buf) // 2]   # median rejects a single-sample spike
        self.peak = max(self.peak, w)
        return w

    def flowing(self):
        return self.robot.stream_visible()     # True / False / None

    def full(self):
        return self.weight() >= self.cfg.full_delta * self.cfg.stop_fraction

    def wrong_sign(self):
        """The raw effort moved strongly OPPOSITE to effort_sign -> a fuller bottle reads the other
        way, so --effort-sign is flipped. Only a big move trips it, so noise / no water don't."""
        raw_move = self.cfg.effort_sign * (self.robot.lift_effort() - self.raw0)
        return raw_move <= -self.cfg.wrong_sign_delta

    def slipped(self):
        """Weight collapsed from its peak -> the bottle slipped in the gripper or poured out."""
        return self.peak >= self.cfg.rising_delta and self.weight() <= self.peak - self.cfg.slip_drop


def fill(robot, cfg=None, res=None):
    """Fill the held bottle at the already-docked fountain pose. res.ok on success."""
    cfg = cfg or FillConfig()
    res = res or Result()

    def phase(name, note=""):
        res.phase = name
        res.log.append((name, note))

    def settle(timeout=15.0):
        ok = yield from robot.wait_motion(timeout)
        return ok

    if not _holding(robot):
        res.ok, res.reason = False, "not holding a bottle: nothing to fill"
        return res

    # ---- PRESENT: mouth into the alcove, under the spout ----
    phase("PRESENT", f"mouth under the spout (lift +{cfg.rise_to_spout * 100:.0f} cm, arm +{cfg.present_depth * 100:.0f} cm)")
    arm0, lift0 = robot.joint("arm"), robot.joint("lift")
    robot.move("lift", lift0 + cfg.rise_to_spout, cfg.lift_speed)
    robot.move("arm", arm0 + cfg.present_depth, cfg.present_speed)
    yield from settle()
    if not _holding(robot):
        res.ok, res.reason = False, "lost the bottle while presenting it"
        return res

    clk = _Clock(robot, cfg)
    present_arm, present_base = robot.joint("arm"), robot.base_pose()[0]

    if cfg.dry_run:
        phase("DRYRUN", "skipping the wait for real water")
        yield from _retract(robot, cfg, arm0, lift0, phase, settle)
        res.ok, res.reason = True, "dry run (no water)"
        return res

    if cfg.present_only:
        phase("PRESENT_ONLY", f"holding the presented pose {cfg.present_hold:.0f}s, then backing out (no fill)")
        yield from robot.wait(cfg.present_hold)
        yield from _retract(robot, cfg, arm0, lift0, phase, settle)
        res.ok, res.reason = True, "present-only (checked the pose, no fill)"
        return res

    # ---- CONFIRM: is water going in? (flowing AND the bottle getting heavier) ----
    phase("CONFIRM", "checking water is going IN the bottle (weight rising)")
    going_in = yield from _weight_rising(robot, clk, cfg, cfg.confirm_time)
    if not going_in and clk.wrong_sign():
        phase("ABORT", "lift effort moved the OPPOSITE way to --effort-sign")
        yield from _retract(robot, cfg, arm0, lift0, phase, settle)
        res.ok, res.reason = False, ("lift effort moved the opposite way while filling: the bottle is "
                                     "probably getting heavier but --effort-sign is flipped. Rerun with "
                                     "the other --effort-sign.")
        return res
    if not going_in:
        seen = clk.flowing()
        note = ("a stream is visible but the bottle isn't filling: it's missing the mouth" if seen
                else "no flow and no weight: the mouth isn't in the sensor zone" if seen is False
                else "no weight gain yet")
        phase("ADJUST", f"{note}; jogging the mouth to catch the stream")
        going_in = yield from _search(robot, clk, cfg, present_arm, present_base, phase)
        if not going_in:
            yield from _retract(robot, cfg, arm0, lift0, phase, settle)
            res.ok, res.reason = False, "couldn't get water into the bottle (gave up searching)"
            return res

    # ---- FILL: hold until full, re-searching if the weight stalls ----
    phase("FILL", "holding under the spout until full")
    t_end = robot.now() + cfg.fill_timeout
    abort = None
    while robot.now() < t_end:
        if clk.full():
            break
        if clk.slipped():
            abort = "weight dropped sharply mid-fill: the bottle may have slipped or poured out"
            break
        if not _holding(robot):
            abort = "dropped the bottle while filling"
            break
        stalled = yield from _stalled(robot, clk, cfg)
        if stalled:
            if clk.slipped():
                abort = "weight dropped sharply mid-fill: the bottle may have slipped or poured out"
                break
            if clk.full():
                break
            phase("ADJUST", "the weight stalled; re-centring the mouth under the stream")
            got = yield from _search(robot, clk, cfg, present_arm, present_base, phase)
            if not got:
                break
            phase("FILL", "holding under the spout until full")
        yield
    filled = clk.full()

    # ---- RETRACT: out of the alcove (stops the hands-free flow), back to travel pose, upright ----
    # always back out, even on an abort, so the arm never stays in the basin
    yield from _retract(robot, cfg, arm0, lift0, phase, settle)

    if abort:
        res.ok, res.reason = False, abort
        res.log.append(("WEIGHT", f"{clk.weight():.2f}, peak {clk.peak:.2f}"))
        return res

    # ---- VERIFY: still held, and heavier than empty => it got water ----
    phase("VERIFY", "")
    held = _holding(robot)
    got_water = clk.weight() >= cfg.rising_delta
    res.ok = held and got_water
    res.reason = ("filled" if filled else "got some water (stopped on timeout)") if res.ok else (
        "dropped the bottle" if not held else "no water went in")
    res.log.append(("WEIGHT", f"{clk.weight():.2f} of {cfg.full_delta * cfg.stop_fraction:.2f} (full target)"))
    return res


def _weight_rising(robot, clk, cfg, timeout):
    """Yield until the bottle's weight climbs by rising_delta within rising_window, or timeout."""
    t_end = robot.now() + timeout
    w0, t0 = clk.weight(), robot.now()
    while robot.now() < t_end:
        w = clk.weight()
        if w - w0 >= cfg.rising_delta:
            return True
        if robot.now() - t0 >= cfg.rising_window:   # slide the window
            w0, t0 = w, robot.now()
        yield
    return clk.weight() - w0 >= cfg.rising_delta


def _stalled(robot, clk, cfg):
    """Yield while the weight keeps climbing; return True if it goes flat for stall_time or the
    bottle slips (so a mid-fill pour isn't hidden for stall_time seconds)."""
    w0, t0 = clk.weight(), robot.now()
    while True:
        w = clk.weight()
        if w - w0 >= cfg.rising_delta:
            return False                            # still filling
        if clk.slipped():
            return True                             # weight collapsed: the FILL loop turns this into an abort
        if robot.now() - t0 >= cfg.stall_time:
            return True                             # flat too long
        if clk.full():
            return False
        yield


def _candidates(cfg):
    """Search offsets (d_base_along_wall, d_arm_toward_wall) in an expanding diamond around 0,
    skipping (0, 0) (already tried). Both axes move the mouth ACROSS the vertical stream. With
    use_base False the base is left alone (precise base jogs are hard on the real robot) and only
    the arm is searched -- for first bring-up or when docking already centres the along-wall axis."""
    step, extent = cfg.search_step, cfg.search_extent
    n = max(1, int(round(extent / step)))
    out = []
    if not cfg.use_base:
        for k in range(1, n + 1):
            out += [(0.0, k * step), (0.0, -k * step)]
        return out
    for ring in range(1, n + 1):
        for i in range(-ring, ring + 1):
            j = ring - abs(i)
            for db, da in {(i * step, j * step), (i * step, -j * step)}:
                if (db, da) not in out:
                    out.append((db, da))
    return out


def _search(robot, clk, cfg, present_arm, present_base, phase):
    """Jog the mouth around the stream (base along the wall + arm toward/away), dwelling at each
    spot to watch the weight. Stop and stay at the first spot where water goes in. Returns True if
    found. Always ends back near a sensible spot."""
    for db, da in _candidates(cfg):
        if cfg.use_base:
            robot.translate_base((present_base + db) - robot.base_pose()[0], cfg.base_speed)
        robot.move("arm", present_arm + da, cfg.arm_speed)
        yield from robot.wait_motion(5.0)
        if not _holding(robot):
            return False
        going_in = yield from _weight_rising(robot, clk, cfg, cfg.search_dwell)
        if going_in:
            return True
    # nothing worked: return to the presented spot so RETRACT is a clean pull-out
    if cfg.use_base:
        robot.translate_base(present_base - robot.base_pose()[0], cfg.base_speed)
    robot.move("arm", present_arm, cfg.arm_speed)
    yield from robot.wait_motion(5.0)
    return False


def _retract(robot, cfg, arm0, lift0, phase, settle):
    """Pull straight out of the alcove, then the travel pose, keeping the bottle upright. Pull the
    arm in BEFORE lowering the lift so the mouth clears the spout first."""
    phase("RETRACT", "out of the alcove, back to the travel pose (upright)")
    robot.move("arm", arm0, cfg.arm_speed)
    yield from settle()
    robot.move("lift", cfg.carry_lift, cfg.lift_speed)
    yield from settle()
