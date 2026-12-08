"""
Find a water bottle with the cameras and pick it up. Pure logic: it talks to a
PickupRobot (robot_api.py), so the MuJoCo sim and the real robot run the same code.

    res = Result()
    for _ in pickup(robot, PickupConfig(scenario="table"), res): ...   # one yield = one control tick

Skills (each a generator; they compose):

  search       head scan (tilt rows x pan sweep), then turn the base and scan again,
               until the tracker has the bottle
  localize     keep the head on it until the estimate is good enough to plan with
  place_base   put the bottle on the arm's line at a comfortable reach: turn in place
               if that's enough, else one smooth curve to a clear grasp pose on the
               obstacle map (base_path.py); if no curve is clear (around a table), navigate
               (Nav2) to a staging pose first (navigation/approach.py); else turn-drive-turn.
               The head keeps tracking it.
  reach        raise + unfold, then extend the arm in steps, re-planning from the fused
               estimate every step (the gripper camera takes over close up): small base
               moves fix the side error, the arm target follows the distance. Last few
               cm slow and blind (cameras can't see that close).
  grasp        close; verify (the gripper stopped on something, and the bottle moves with
               the gripper when we lift a little); on a miss back off and retry from place_base.

Scenarios differ only in the grasp height and the end:
  table    bottle stands on a table / floor: grasp at a fixed fraction of its height,
           lift it clear, pull it in
  handoff  a person holds it out: grasp above their hand, wait for them to let go
"""
import dataclasses
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from water_bottle_robot.manipulation.handoff_controller import Kinematics, Limits, Result, give_bottle, plan_turn
from water_bottle_robot.manipulation.robot_api import BottleView


class TaskFailed(Exception):
    pass


class BottleLost(Exception):
    pass


@dataclass
class PickupConfig:
    scenario: str = "table"            # table | handoff
    bottle_height: float = 0.27        # m, total (the grasp height is planned from it)
    kin: Kinematics = field(default_factory=Kinematics)
    # free-space moves near Hello Robot's own default speeds (the old 0.10 m/s lift at --speed 0.3 made
    # a 0.35 m lift move take 12 s); the last few cm to the bottle stay slow (arm_approach_speed)
    lim: Limits = field(default_factory=lambda: Limits(lift_speed=0.13, arm_speed=0.16, wrist_speed=1.2))
    # search
    search_mode: str = "look"                    # look: glance (quick head jumps, still looks), then turn the
                                                 # body for the back half (search_look). sweep: pan continuously.
                                                 # grid: the old stop-and-look scan
    # look: speeds by stage. Jumps between views are fast (frames during them are blurred anyway);
    # the camera holds still while it looks (motion blur at 15 Hz ruins detection above ~0.15 rad/s)
    saccade_speed: float = 0.8                   # rad/s, head pan/tilt between views. Slow and smooth: at 2.0
                                                 # the real robot's frames after each jump were still shaky
    look_dwell: float = 0.6                      # s holding still at each view (~9 frames at 15 Hz)
    look_step: float = 0.6                       # rad between views (the head camera is ~0.73 rad wide)
    look_window: tuple = (-3.2, 0.1)             # rad of head pan the glance covers without turning the body:
                                                 # ~190 deg on the arm's side (-pi/2 = along the arm), where a
                                                 # bottle can be reached without turning. The base turns ~180 deg
                                                 # for the other side. The head starts straight ahead (pan 0, one
                                                 # end of this), so it sweeps once across
    look_tilts: tuple = (-0.45,)                 # rad: one row, table tops 0.3 m .. the horizon. Never lower:
                                                 # down there it saw only the robot and the floor next to it
                                                 # (false sightings, all rejected, on robot 3061)
    search_min_tilt: float = -0.6                # rad: the head never tilts below this while searching (a low
                                                 # sighting is centred as far as this allows: it stays in view)
    head_z: float = 1.25                         # m: the head camera's height (for that limit)
    body_turn: str = "discrete"                  # discrete: turn ~180 deg, then glance (simple; the default).
                                                 # stabilized: the base turns steadily while the head holds its
                                                 # gaze between jumps (needs drive_velocity; with position goals at
                                                 # 10 Hz the head steps and most frames blur); auto: stabilized if
                                                 # the robot can
    body_turn_speed: float = 0.7                 # rad/s
    sweep_speed: float = 0.3                     # rad/s: at 15 Hz a frame every 0.02 rad; the view is
                                                 # ~0.7 rad wide, so a bottle stays in it ~2 s (~35 frames)
    confirm_time: float = 1.2                    # s: a sighting is held still this long to be confirmed...
    confirm_hits: int = 3                        # ...by this many more head measurements (a one-frame false
                                                 # positive gets none; a far bottle on the robot got 2-3 at 4 fps)...
    confirm_dist: float = 0.12                   # m: ...that stay this close to where it is with the head still on it
    confirm_max: float = 3.6                     # s: the window stretches up to this while it keeps being seen
    search_first_look: float = 1.0               # s: look where the head points before sweeping
    second_look_time: float = 3.0                # s: before giving up, a longer look at each rejected spot (a far
                                                 # bottle the detector only catches now and then looks like a
                                                 # one-frame false positive in the 1.2 s confirm window)
    sweep_tilts: tuple = (-0.45, -0.8)           # rad: -0.45 covers table tops 0.4 m .. the horizon from
                                                 # the 1.3 m camera (69 deg tall view); -0.8 for near/low
    search_tilts: tuple = (-0.5, -0.8, -0.25)    # rad, rows of the grid scan
    search_pan_step: float = 0.55                # rad (~ the head camera's horizontal view)
    search_pan_range: tuple = (-3.4, 1.6)        # rad, inside the head's range (-4.04 .. 1.73)
    search_dwell: float = 0.7                    # s per head pose
    search_base_turns: int = 2                   # turn the base and scan again this many times
    # localize / plan
    localize_sigma: float = 0.05                 # m: good enough to drive toward
    localize_timeout: float = 6.0
    reach_arm: float = 0.30                      # m: arm extension we place the base for (0.155..0.48)
    reach_band: tuple = (0.22, 0.38)             # m: no base move if the grasp arm falls in here (narrow:
                                                 # the head camera's distance can be a few cm off)
    place_arms: tuple = (0.30, 0.34, 0.37)       # m: arm extensions the base may be placed for, preferred
                                                 # first (longer stands back: bottle further onto a table)
    turn_speed: float = 0.6                      # rad/s
    use_map: bool = True                         # plan the base route on the robot's obstacle map, if it has one
    smooth_place: bool = True                    # one curve to the grasp pose, followed on odom (base_path.py),
                                                 # on robots that drive by velocity; else turn-drive-turn
    nav_stage: bool = True                       # no clear curve: navigate (Nav2) to a staging pose it can start
                                                 # from first, on robots that can (navigation/approach.py)
    survey_dwell: float = 0.35                   # s per head pose when mapping around the bottle
    drive_speed: float = 0.16                    # m/s
    # reach (closed loop)
    side_tol: float = 0.01                       # m off the arm's line that we accept (before extending)
    final_side_tol: float = 0.015                # m: at the pre-grasp, only fix bigger errors than this
    # Travel pose: the wrist stays STRAIGHT (yaw 0, out along the arm) the whole time, arm in, lift high,
    # so the lowest point of the gripper (or of a held bottle) clears table tops. The wrist never swings
    # next to the mast (that swing hit the lift's rail on the robot), and nothing needs unfolding at
    # the bottle: only the lift comes down to the grasp height. The gripper sticks out ~0.25 m on the
    # arm side above HIGH_Z; the planner checks it against the map's high layer (occupancy.ARM_BOX).
    travel_clear_z: float = 0.85                 # m: lowest point of the gripper / held bottle while traveling
    swing_arm: float = 0.10                      # m: the ONE fold-out (a run that starts with the wrist folded,
                                                 # e.g. Hello Robot's stow) happens with the arm out this far:
                                                 # at arm 0 the gripper's swing hits the lift's rail
    side_fix_max: float = 0.06                   # m: bigger side errors -> re-place the base
    final_sigma: float = 0.015                   # m: needed before the blind final approach
    final_wait: float = 2.0                      # s to wait for the gripper camera at the pre-grasp
    gripper_look_back: float = 0.15              # m: without a gripper-camera view yet, the arm first goes out
                                                 # to this far short of the grasp and looks (the head's view up
                                                 # close is partly blocked by the gripper itself)
    lift_tol: float = 0.015                      # m: re-aim the lift during the reach if the height estimate moves more
    # grasp
    grasp_frac: float = 0.40                     # table: grasp at this fraction of the bottle's height
    verify_lift: float = 0.04                    # m: lift this much to check the bottle comes along
    verify_look: float = 0.6                     # s of head measurements before and after that lift
    verify_min_views: int = 3                    # ...at least this many each, or vision can't tell
    verify_rise_frac: float = 0.5                # held: the head saw it rise >= this x verify_lift
    verify_max_shift: float = 0.05               # m: ...and not jump sideways more than this
    grip_effort_margin: float = 8.0              # gripper effort (robot units; % on Stretch) above the
    # closing past 0% with nothing in it also stalls (the fingertips press together at ~0%), so a
    # small effort difference doesn't prove a miss until real runs show the gap: effort can only
    # confirm a grasp unless this is set (after checking gripper_effort in the run CSVs)
    grip_effort_rejects: bool = False
                                                 # empty close that means it's squeezing the bottle
    attempts: int = 3
    grasp_check_vision: bool = True              # False: decide held/missed from the gripper's finger
    # position only (pickup_ros --grasp-check gripper): no verify lift, no head-camera check
    grasp_if_unsure: bool = True                 # if neither the cameras nor the effort can tell, assume
    # it's held and go on (the default). False = treat 'can't confirm' as a miss: retry, and abort
    # rather than drive off possibly empty (set it for the full trip -- pickup_ros --strict-grasp)
    lift_clear: float = 0.06                     # m: table: lift this much before pulling in
    hand_clearance: float = 0.07                 # handoff: grasp this far above the hand
    hand_top_above_bottom: Optional[float] = None   # handoff: where the hand holds it (m above its bottom)
    stop_after: Optional[str] = None             # "search" | "place" | "reach": stop there (first robot tests)
    handover: bool = False                       # after the pickup, hold the bottle out and let go when a
                                                 # person tugs on it (handoff_controller.give_bottle)
    handover_arm: float = 0.30                   # m: arm extension to hold it out at (no more than the grasp's:
                                                 # the arm just came back through that space)
    handover_timeout: float = 30.0               # s to wait for someone to take it (they may have to walk over)
    carry: bool = False                          # handoff scenario: still fold into the travel pose after taking
                                                 # the bottle (to drive with it, e.g. to the fountain)


class Ctx:
    def __init__(self, robot, cfg, res):
        self.robot, self.cfg, self.res = robot, cfg, res
        self.track = True          # keep the head locked on the bottle while waiting (off: search, mapping)
        self.lock = None           # odom (x, y, z) the head is locked on: the bottle's last known spot
        # the reach works from the estimate taken BEFORE the arm moves (ref, odom) and the gripper
        # camera: once the gripper is up near the bottle it hides part of it from the head
        self.ref = None            # odom (x, y, z)
        self.ref_view = None       # the BottleView it came from (covariance, sources...)
        self.ref_remembered = False   # ref is only remembered (nothing saw it after the drive)
        self.gripper_saw = False   # the gripper camera saw it during this reach
        self.rejected_all = []     # odom spots the search rejected (for a second look before giving up)
        self.holding = False       # the bottle is in the gripper (travel pose goes higher, stays open)
        self.confirmed = None      # the last view the search confirmed (a fallback if it drops out)
        self.grip_empty_effort = None   # gripper effort closed on nothing, this run (grasp check)

    def phase(self, name, note=""):
        self.res.phase = name
        self.res.log.append((name, note))

    def note(self, name, note=""):
        self.res.log.append((name, note))

    def aim(self):
        """Point the head at the bottle: where the localizer sees it, else its last known spot in
        odom. Held there through turns and drives (it used to follow only while the bottle was
        reported: on the robot a turn slid it out of view, the head stayed put, and it was lost)."""
        r = self.robot
        v = r.bottle()
        if v is not None:
            self.lock = _odom3(r, v)
        if self.lock is None:
            return v
        x, y, yaw = r.base_pose()
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = self.lock[0] - x, self.lock[1] - y
        r.look_at((c * dx + s * dy, -s * dx + c * dy, self.lock[2]))
        return v

    # waiting with the head locked on the bottle
    def wait(self, gen, look_every=0.2):
        r = self.robot
        k, n = 0, max(1, int(look_every / r.dt))
        try:
            while True:
                next(gen)
                k += 1
                if self.track and k % n == 0:
                    self.aim()
                yield
        except StopIteration as e:
            return e.value

    def settle(self, timeout=20.0):
        ok = yield from self.wait(self.robot.wait_motion(timeout))
        if not ok:
            self.res.timeouts += 1
            self.note("TIMEOUT", self.res.phase)
        return ok

    def pause(self, s):
        yield from self.wait(self.robot.wait(s))


# ------------------------------------------------------------------ skills

def search(ctx: Ctx):
    """Find the bottle with the head camera. Returns True if found."""
    if ctx.cfg.search_mode == "grid":
        return (yield from search_grid(ctx))
    if ctx.cfg.search_mode == "sweep":
        return (yield from search_sweep(ctx))
    return (yield from search_look(ctx))


# ---- search by looking around, the way a person does: glance, then turn around ----

HEAD_PAN = (-4.04, 1.73)      # rad: the head's range. It can't wrap around (its cables)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _pan_for(world_yaw, base_yaw, near, max_jump=None):
    """Head pan that looks along world_yaw, inside HEAD_PAN, the solution nearest `near` (or None).
    max_jump: also None if that solution is farther than this from `near` (while the body turns
    the head must not swing round the long way to a wrapped-around solution)."""
    a = _wrap(world_yaw - base_yaw)
    cands = [a + k * 2 * math.pi for k in (-1, 0, 1) if HEAD_PAN[0] + 0.05 <= a + k * 2 * math.pi <= HEAD_PAN[1] - 0.05]
    if max_jump is not None:
        cands = [p for p in cands if abs(p - near) <= max_jump]
    return min(cands, key=lambda p: abs(p - near)) if cands else None


class _Seen:
    """World yaws the head has looked along (at the current tilt row). A view is covered if one
    was taken within half a step of it (fixed bins rounded an edge view up to a bin the camera
    never saw: a bottle there was skipped after the turn)."""
    def __init__(self, step):
        self.step, self.yaws = step, []

    def add(self, yaw):
        self.yaws.append(_wrap(yaw))

    def covered(self, yaw):
        return any(abs(_wrap(yaw - y)) <= self.step / 2 for y in self.yaws)

    def full(self):
        return all(self.covered(k * self.step) for k in range(int(math.ceil(2 * math.pi / self.step))))


def _stop_and_confirm(ctx, rejected):
    """There's a sighting: stop the head (and the base) and debounce it. True if confirmed."""
    r = ctx.robot
    if getattr(r, "drives_velocity", False):
        r.stop_base()
    r.move("head_pan", r.joint("head_pan"), ctx.cfg.saccade_speed)
    r.send()
    bad = yield from _confirm(ctx)
    if bad is None:
        return True
    rejected.append(bad)
    return False


def _look(ctx, pan, tilt, rejected, seen):
    """Jump the head to (pan, tilt), then hold still look_dwell s. True if the bottle is confirmed
    (a sighting during the jump stops the head right there)."""
    r, c = ctx.robot, ctx.cfg
    r.move("head_tilt", float(tilt), c.saccade_speed)
    r.move("head_pan", float(pan), c.saccade_speed)
    r.send()
    t = 0.0
    while abs(r.joint("head_pan") - pan) > 0.04 or abs(r.joint("head_tilt") - tilt) > 0.05:
        if _sighting(ctx, rejected) and (yield from _stop_and_confirm(ctx, rejected)):
            return True
        yield
        t += r.dt
        if t > 4.0:
            break
    t = 0.0
    while t < c.look_dwell:
        if _sighting(ctx, rejected) and (yield from _stop_and_confirm(ctx, rejected)):
            return True
        yield
        t += r.dt
    seen.add(r.base_pose()[2] + r.joint("head_pan"))
    return False


def _glance(ctx, tilt, rejected, seen, window=None):
    """Look across the head's window (default cfg.look_window) without moving the base: from where
    the head points to the nearer end, then the other side; views already covered (in the world)
    are skipped."""
    r, c = ctx.robot, ctx.cfg
    lo, hi = window or c.look_window
    n = max(1, int(math.ceil((hi - lo) / c.look_step)))
    pans = list(np.linspace(lo, hi, n + 1))
    here = r.joint("head_pan")
    left = [p for p in pans if p > here]
    right = [p for p in reversed(pans) if p <= here]
    order = right + left if here - lo < hi - here else left + right
    yaw = r.base_pose()[2]
    for pan in order:
        if seen.covered(yaw + pan):
            continue
        if (yield from _look(ctx, pan, tilt, rejected, seen)):
            return True
    return False


def _body_turn_stabilized(ctx, total, tilt, rejected, seen):
    """Turn the base by `total` rad at body_turn_speed while the head keeps its gaze still in the
    world, jumping ahead by look_step after each look (how a person turns around: the eyes hold,
    then flick ahead). Every look is still though the base never stops."""
    r, c = ctx.robot, ctx.cfg
    sgn = 1.0 if total > 0 else -1.0
    yaw0 = r.base_pose()[2]
    turned, yaw_prev = 0.0, yaw0             # summed step by step: a wrapped yaw0 -> yaw difference
    #                                          flips sign at 180 deg, and a half turn never ended
    gaze = yaw0 + r.joint("head_pan") + sgn * c.look_step
    held, t_cmd, t = 0.0, 1e9, 0.0
    try:
        while True:
            yaw = r.base_pose()[2]
            turned += _wrap(yaw - yaw_prev)
            yaw_prev = yaw
            if sgn * turned >= abs(total) - 0.02 or t > abs(total) / c.body_turn_speed + 10.0:
                break
            r.drive_velocity(0.0, sgn * c.body_turn_speed)
            jump = 2 * c.look_step                              # holding, or one jump ahead: never a swing
            cur = r.joint("head_pan")
            pan = _pan_for(gaze, yaw, cur, jump)
            if pan is None or held >= c.look_dwell:
                if pan is not None:
                    seen.add(gaze)
                nxt = _pan_for(gaze + sgn * c.look_step, yaw, cur, jump)
                if nxt is not None:                             # jump ahead
                    gaze, pan, held = gaze + sgn * c.look_step, nxt, 0.0
                elif pan is None:                               # can't even hold it (shouldn't happen):
                    pan = HEAD_PAN[0] + 0.1 if sgn < 0 else HEAD_PAN[1] - 0.1   # the edge
                # else: the next view is past the head's limit -- keep holding this one (still
                # frames) while the base turn carries the head away from the limit
            on_target = abs(r.joint("head_pan") - pan) < 0.05
            if t_cmd >= 0.1 or not on_target:                   # head goals at ~10 Hz while it tracks
                r.move("head_pan", float(pan), c.saccade_speed)
                r.move("head_tilt", float(tilt), c.saccade_speed)
                r.send()
                t_cmd = 0.0
            if on_target:
                held += r.dt
                if _sighting(ctx, rejected) and (yield from _stop_and_confirm(ctx, rejected)):
                    return True
            yield
            t += r.dt
            t_cmd += r.dt
    finally:
        r.stop_base()
    return False


class _TurnObstacles:
    """What a turn in place can hit, in odom: `low` points against the base footprint, `high`
    points (above HIGH_Z) against the stowed gripper too, each with its own padding (a map cell's
    half width; ~1 cm for lidar points). `source` says where the low ones came from (for the log)."""

    def __init__(self, low, low_pad, high, high_pad, source):
        self.low, self.low_pad = np.asarray(low, float).reshape(-1, 2), low_pad
        self.high, self.high_pad = np.asarray(high, float).reshape(-1, 2), high_pad
        self.source = source


def _cells(grid, occ):
    ij = np.argwhere(occ)
    return grid.origin + (ij + 0.5) * grid.res if len(ij) else np.zeros((0, 2))


def _turn_obstacles(r, grid):
    """What a turn in place is checked against. The base: the lidar when there's a fresh scan (all
    around, at base height, live; the head's map is blind right behind the base, where the mast
    hides it, and on robot 3061 specks there refused every turn), else the head's map. The stowed
    gripper: always the head's high layer (the lidar's one plane at ~0.2 m can't see table tops or
    anything else up at the arm). None if there's nothing to check against."""
    scan = r.scan_points() if hasattr(r, "scan_points") else None
    if grid is None and scan is None:
        return None
    high = _cells(grid, grid.occupied_high()) if grid is not None else np.zeros((0, 2))
    hpad = grid.res / 2 if grid is not None else 0.0
    if scan is not None:
        return _TurnObstacles(scan, 0.01, high, hpad, "lidar")
    return _TurnObstacles(_cells(grid, grid.occupied()), grid.res / 2, high, hpad, "head map")


def _box_radius(box):
    x0, x1, y0, y1 = box
    return max(math.hypot(a, b) for a in (x0, x1) for b in (y0, y1))


def _hits(obs, x, y, yaw, margin=0.04):
    """Obstacle points (odom x, y, high?) the robot would overlap at pose (x, y, yaw), nearest
    first: the base footprint against the low ones, the stowed gripper (ARM_BOX) against high ones."""
    from water_bottle_robot.perception.occupancy import ARM_BOX, FOOTPRINT
    out = []
    c, s = math.cos(yaw), math.sin(yaw)
    for pts, pad, box, high in ((obs.low, obs.low_pad, FOOTPRINT, False), (obs.high, obs.high_pad, ARM_BOX, True)):
        if not len(pts):
            continue
        pad = pad + margin
        dx, dy = pts[:, 0] - x, pts[:, 1] - y
        bx, by = c * dx + s * dy, -s * dx + c * dy           # in the frame of the robot at that pose
        inside = (bx >= box[0] - pad) & (bx <= box[1] + pad) & (by >= box[2] - pad) & (by <= box[3] + pad)
        out += [(float(px), float(py), high) for px, py in pts[inside]]
    out.sort(key=lambda q: math.hypot(q[0] - x, q[1] - y))
    return out


def _turn_blockers(obs, x, y, margin=0.04):
    """Obstacle points (odom) close enough to the base to be hit by some turn in place."""
    from water_bottle_robot.perception.occupancy import ARM_BOX, FOOTPRINT
    out = []
    for pts, pad, box in ((obs.low, obs.low_pad, FOOTPRINT), (obs.high, obs.high_pad, ARM_BOX)):
        if len(pts):
            d = np.hypot(pts[:, 0] - x, pts[:, 1] - y)
            out += [tuple(p) for p in pts[d <= _box_radius(box) + margin + pad]]
    return out


def _clear_angle(obs, x, y, yaw, angle, step=math.radians(5)):
    """How far (rad, same sign as angle) the robot can turn in place from yaw before its footprint
    (base, and the stowed gripper against high obstacles) would hit something. Points it already
    overlaps where it stands don't count: nothing real can be there (it's the robot itself; on
    robot 3061 specks at the base's corners refused every turn)."""
    here = {(round(p[0], 3), round(p[1], 3)) for p in _hits(obs, x, y, yaw)}
    n = int(abs(angle) / step)
    sgn = 1.0 if angle > 0 else -1.0
    for k in range(1, n + 1):
        if any((round(p[0], 3), round(p[1], 3)) not in here for p in _hits(obs, x, y, yaw + sgn * k * step)):
            return sgn * (k - 1) * step
    return angle


def _clear_turn(ctx, turn, tilt):
    """The search turn, checked along the arc it sweeps (not the full circle): the base against
    the lidar (or the head's map without it), the stowed gripper against tall obstacles. If it's
    blocked, a moment for fresh data (a person walking past), then the clearer direction, as far
    as it's clear. Returns the turn (rad) or None."""
    r = ctx.robot
    obs = _turn_obstacles(r, r.obstacle_map())
    if obs is None:
        return turn
    x, y, yaw = r.base_pose()
    if abs(_clear_angle(obs, x, y, yaw, turn)) >= abs(turn) - 1e-6:
        return turn
    cs, sn = math.cos(yaw), math.sin(yaw)

    def base_xy(q):
        return cs * (q[0] - x) + sn * (q[1] - y), -sn * (q[0] - x) + cs * (q[1] - y)
    blk = _turn_blockers(obs, x, y)
    # no look at the blocker: it's next to the base, so the head would look down (never during the
    # search). Just a moment for fresh data (a scan is 0.1 s; the map is published at 1 Hz)
    ctx.note("TURN_CHECK", f"the turn may be blocked: checking fresh data ({obs.source})")
    yield from ctx.pause(0.5 if obs.source == "lidar" else 1.5)
    obs = _turn_obstacles(r, r.obstacle_map()) or obs
    ways = [_clear_angle(obs, x, y, yaw, a) for a in (turn, -turn)]
    best = max(ways, key=abs)
    if abs(best) >= abs(turn) - 1e-6:
        return best
    # what stops each direction, in the base frame (the 3 nearest points only hid the real blocker)
    why = []
    here = {(round(p[0], 3), round(p[1], 3)) for p in _hits(obs, x, y, yaw)}
    for a, got in zip((turn, -turn), ways):
        step = math.radians(5) * (1 if a > 0 else -1)
        hits = [p for p in _hits(obs, x, y, yaw + got + step) if (round(p[0], 3), round(p[1], 3)) not in here]
        side = "left" if a > 0 else "right"
        how = f"can't turn {side} at all" if abs(got) < math.radians(1) else f"{side} only {math.degrees(got):+.0f} deg"
        why.append(f"{how}, stopped by " + (", ".join(
            "{:+.2f},{:+.2f}{}".format(*base_xy(p), " (high)" if p[2] else "") for p in hits[:3]) or "nothing found"))
    ctx.note("TURN_BLOCKED", "; ".join(why) + f" (m, base frame now; base checked against the {obs.source})")
    if hasattr(r, "save_map"):
        r.save_map("turn_blocked")
    where = "; ".join("{:+.2f}, {:+.2f}".format(*base_xy(q))
                      for q in sorted(blk, key=lambda q: math.hypot(q[0] - x, q[1] - y))[:3])
    if abs(best) >= 0.5:
        ctx.note("PARTIAL_TURN", f"only {math.degrees(best):+.0f} deg is clear (obstacles at {where} m, base frame)")
        return best
    ctx.note("NO_TURN", f"turning either way would hit something at {where} m (base frame): head only")
    return None


def search_look(ctx: Ctx):
    """Find the bottle the way a person looks around:
      1. head straight ahead at the search tilt (wherever it was left: a previous run left it
         looking at the floor or the robot itself), then one still look there
      2. glance across ~190 deg on the arm's side (look_window) with the head: quick jumps
         between still looks (_glance), the base still
      3. turn the body ~180 deg (toward the side the head ended on) for the other side; with
         velocity control the head holds its gaze while the base turns and jumps ahead between
         looks; then glance again at the views not covered yet. If the turn is blocked, the head
         covers the rest of its own range instead
      4. only then the lower tilt row (near / floor)
    Every sighting is debounced (_confirm) before it counts."""
    r, c = ctx.robot, ctx.cfg
    rejected = []
    ctx.phase("SEARCH")
    stabilized = c.body_turn == "stabilized" or (c.body_turn == "auto" and getattr(r, "drives_velocity", False))
    ctx.track = False
    try:
        # a known start: head straight ahead at the first row's tilt, still, then a first look
        r.move("head_pan", 0.0, c.saccade_speed)
        r.move("head_tilt", float(c.look_tilts[0]), c.saccade_speed)
        r.send()
        yield from ctx.settle(5.0)
        first = _Seen(c.look_step)
        t = 0.0
        while t < c.search_first_look:
            if _sighting(ctx, rejected):
                bad = yield from _confirm(ctx)
                if bad is None:
                    return _found(ctx, "(straight ahead)")
                rejected.append(bad)
            yield
            t += r.dt
        first.add(r.base_pose()[2] + r.joint("head_pan"))
        for row, tilt in enumerate(c.look_tilts):
            seen = first if row == 0 else _Seen(c.look_step)
            if (yield from _glance(ctx, tilt, rejected, seen)):
                return _found(ctx, f"(glance, tilt {tilt:.2f})")
            # before turning away from them: a longer look at spots rejected so far
            if (yield from _second_look(ctx)):
                return _found(ctx, "(second look at a rejected spot)")
            # the back: turn ~180 deg toward the side the head ended on, so the front window covers it
            lo, hi = c.look_window
            sgn = -1.0 if r.joint("head_pan") < (lo + hi) / 2 else 1.0
            turn = sgn * math.pi
            turn = yield from _clear_turn(ctx, turn, tilt)
            if turn is None:
                # can't turn: the head covers the rest of its own range instead (all but ~30 deg
                # behind; the lift may hide some of it), better than not looking there at all
                for win in ((hi, HEAD_PAN[1] - 0.05), (HEAD_PAN[0] + 0.05, lo)):
                    if win[1] - win[0] > 0.1 and (yield from _glance(ctx, tilt, rejected, seen, win)):
                        return _found(ctx, f"(head only, tilt {tilt:.2f})")
                continue
            ctx.note("SEARCH_TURN", f"turning {math.degrees(turn):+.0f} deg "
                                    f"({'gaze held while turning' if stabilized else 'then a glance'})")
            rejected.clear()                    # spots rejected from here may look different from there
            if stabilized:
                if (yield from _body_turn_stabilized(ctx, turn, tilt, rejected, seen)):
                    return _found(ctx, f"(turning, tilt {tilt:.2f})")
            else:
                r.turn_base(turn, c.body_turn_speed)
                yield from ctx.settle()
            # the front window again, from the new heading: only the views not covered yet
            if (yield from _glance(ctx, tilt, rejected, seen)):
                return _found(ctx, f"(after turning, tilt {tilt:.2f})")
        if (yield from _second_look(ctx)):
            return _found(ctx, "(second look at a rejected spot)")
    finally:
        ctx.track = True
    return False


def _second_look(ctx, max_spots=3):
    """Before turning away, and before giving up: back to each rejected spot for a longer still
    look. It counts if the head's own measurements there agree twice more (with the first sighting,
    the confirm's three; over second_look_time instead of 1.2 s). Sim trial: a bottle 1.9 m away
    was seen once, rejected, and the search ended."""
    r, c = ctx.robot, ctx.cfg
    spots, keep = [], []
    for q in ctx.rejected_all:
        if all(np.linalg.norm(q[:2] - s[:2]) > 0.3 for s in spots):
            spots.append(q)
    looked = 0
    for q in spots:
        pb = _base3(r, q)
        pan = _pan_for(math.atan2(pb[1], pb[0]) + r.base_pose()[2], r.base_pose()[2], r.joint("head_pan"))
        if pan is None or looked >= max_spots:
            keep.append(q)                             # out of the head's range from here: maybe later
            continue
        looked += 1
        ctx.note("SECOND_LOOK", f"a longer look at {np.round(q, 2).tolist()} (odom), rejected earlier")
        r.forget_bottle()
        r.look_at(_no_lower_than(pb, c), c.saccade_speed)
        r.send()
        yield from ctx.settle(5.0)
        since, t = r.now(), 0.0
        while t < c.second_look_time:
            pts = [p for p in r.camera_points("head", since) if np.linalg.norm(np.asarray(p)[:2] - pb[:2]) < 0.3]
            v = r.bottle()
            if v is not None and _agreeing(pts, c.confirm_dist) >= 2:
                ctx.confirmed = v
                return True
            yield
            t += r.dt
    ctx.rejected_all = keep                            # each spot gets one second look
    return False


def _found(ctx, how):
    # the localizer may drop it for a moment right after confirming (seen on the robot: this
    # crashed the run): fall back to the view that was confirmed
    v = ctx.robot.bottle() or getattr(ctx, "confirmed", None)
    if v is None:
        ctx.note("FOUND", f"(no estimate this instant) {how}")
    else:
        ctx.note("FOUND", f"at {np.round(v.position, 2).tolist()} (base frame) by {list(v.sources)} {how}")
        ctx.lock = _odom3(ctx.robot, v)          # the head stays locked on it from here
    return True


def _agreeing(pts, dist):
    """The most measurements within `dist` of their median (0 if none)."""
    if not len(pts):
        return 0
    a = np.asarray(pts, float)
    med = np.median(a, axis=0)
    return int((np.linalg.norm(a - med, axis=1) < dist).sum())


def _no_lower_than(p, c):
    """The point to aim the head at to look toward p (base frame) without tilting below
    search_min_tilt: p itself, or a point above it."""
    d = math.hypot(p[0], p[1])
    z = max(p[2], c.head_z + d * math.tan(c.search_min_tilt))
    return np.array([p[0], p[1], z])


def _base3(r, p):
    """An odom (x, y, z) point in the current base frame."""
    x, y, yaw = r.base_pose()
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c * (p[0] - x) + s * (p[1] - y), -s * (p[0] - x) + c * (p[1] - y), p[2]])


def _remembered(ctx, why):
    """The bottle where it was last seen (ctx.lock), when nothing sees it right now: at the grasp
    pose the stowed gripper is between the head and the bottle (robot 3061 gave up on an accurate
    drive, 0.8 cm from the pose, as 'lost'). The reach then needs the gripper camera to see it
    before closing. Raises BottleLost if it was never seen."""
    if ctx.lock is None:
        raise BottleLost(why)
    ctx.note("REMEMBERED", f"{why}: going on where it was last seen (the gripper camera must confirm it)")
    ctx.ref_remembered = True
    tmpl = ctx.ref_view or ctx.confirmed
    pos = _base3(ctx.robot, ctx.lock)
    if tmpl is None:
        return BottleView(pos, np.eye(3) * 0.02 ** 2, 0.0, {}, 0, 0)
    return dataclasses.replace(tmpl, position=pos, age=0.0)


def _reach_view(ctx, gen):
    """What the reach acts on. The gripper camera's own measurements when it has fresh ones (it
    has the clear, close view); else the reference taken before the arm moved, where the base is
    now. Head-only updates during the reach are ignored: the gripper hides part of the bottle from
    the head (robot 3061: the estimate slid 11 cm as the lift came down, and a good reach was
    refused as '8 cm off the arm's line'). A new tracker generation is the same bottle if it's
    within confirm_dist of the reference."""
    r, c = ctx.robot, ctx.cfg
    v = r.bottle()
    tmpl = v if v is not None else ctx.ref_view
    if tmpl is None:
        return None
    ref = _base3(r, ctx.ref) if ctx.ref is not None else None
    g = r.camera_points("gripper", r.now() - 0.6)
    if len(g) >= 2:
        ctx.gripper_saw = True
        return dataclasses.replace(tmpl, position=np.median(np.asarray(g, float), axis=0), age=0.0, generation=gen)
    if v is not None and v.seen_by("gripper", 0.6):
        ctx.gripper_saw = True
        if ref is None or np.linalg.norm(np.asarray(v.position) - ref) < 2 * c.confirm_dist:
            return dataclasses.replace(v, generation=gen)
        return v                                  # far from the reference: _check calls it moved
    if ref is not None:
        return dataclasses.replace(tmpl, position=ref, age=0.0, generation=gen)
    return v


def _straight_clear(ctx, p, drive):
    """With the head's map blocked: is turning to face the bottle (base frame p) and driving
    `drive` m straight at it clear, by the live lidar for the base and the map's tall obstacles
    for the stowed gripper? False without a lidar scan."""
    from water_bottle_robot.perception.occupancy import ARM_BOX, FOOTPRINT
    r = ctx.robot
    obs = _turn_obstacles(r, r.obstacle_map())
    if obs is None or obs.source != "lidar":
        return False
    x, y, yaw = r.base_pose()
    face = math.atan2(p[1], p[0])
    if abs(_clear_angle(obs, x, y, yaw, face)) < abs(face) - 1e-6:
        return False
    h = yaw + face
    c, s = math.cos(h), math.sin(h)

    def ahead(pts, box, pad):                  # points the box sweeps driving `drive` along h
        if not len(pts):
            return False
        dx, dy = pts[:, 0] - x, pts[:, 1] - y
        bx, by = c * dx + s * dy, -s * dx + c * dy
        return bool(((bx >= box[0] - pad) & (bx <= box[1] + drive + pad) &
                     (by >= box[2] - pad) & (by <= box[3] + pad)).any())
    return not ahead(obs.low, FOOTPRINT, obs.low_pad + 0.05) and not ahead(obs.high, ARM_BOX, obs.high_pad + 0.04)


def _odom3(r, v):
    x, y = to_odom(r.base_pose(), v.position)
    return np.array([x, y, v.position[2]])


def _confirm(ctx):
    """Debounce a sighting: with the head still, the localizer must keep seeing the bottle
    (confirm_hits more head measurements in the same track, staying within confirm_dist; the
    window is confirm_time, stretched while sightings keep coming, up to confirm_max), or the
    head and the gripper camera both seeing it at the same spot. A one-frame false positive fails this. Returns the position (odom) of a
    rejected sighting, or None if it's confirmed."""
    r, c = ctx.robot, ctx.cfg
    v0 = r.bottle()
    if v0 is None:
        return None
    p0, g0 = _odom3(r, v0), v0.generation
    since = r.now() - 0.3                # the head's own measurements from about the first sighting on
    # center it (it may be at the edge of the view, or a gripper-camera sighting) and only start
    # counting once the head has stopped there: frames taken on the way are blurred
    r.look_at(_no_lower_than(v0.position, c), c.saccade_speed)
    r.send()
    # still = pan AND tilt (the tilt is often the one still moving: a reference taken mid-tilt was
    # an outlier on the robot, and every later estimate looked "too far" from it)
    prev, still, t = (r.joint("head_pan"), r.joint("head_tilt")), 0, 0.0
    while still < 3 and t < 2.0:
        yield
        t += r.dt
        cur = (r.joint("head_pan"), r.joint("head_tilt"))
        still = still + 1 if max(abs(cur[0] - prev[0]), abs(cur[1] - prev[1])) < 0.004 else 0
        prev = cur
    v = r.bottle()
    if v is None or v.generation != g0:
        v = v0
    else:
        # the reference is where it is with the head still on it: the first sighting is often from
        # a frame taken mid-jump with the bottle at the edge of the view (on the robot 18 cm off,
        # so a bottle seen 10 more times was rejected as "moving")
        p0 = _odom3(r, v)
    # hits count from the first sighting (same track): with the head centring it slowly, a far
    # bottle the detector only catches in a short burst would otherwise be half over by now
    n0 = v0.n
    # the window starts at confirm_time and stretches while sightings keep coming (each one gives
    # confirm_time more, up to confirm_max): a one-frame false positive is dropped in confirm_time,
    # while a real bottle seen on only some frames (far away, or a slow detector) still confirms
    t, deadline, last_n, last_raw = 0.0, c.confirm_time, n0, 0
    while t < deadline:
        v = r.bottle()
        # the head camera's OWN measurements agreeing with each other (the base is still): the fused
        # estimate can drift though the bottle is seen every frame (on robot 3061 a sighting seen 18
        # more times in 1.4 s was rejected: the track was still converging / mixing in the gripper
        # camera's view)
        raw = _agreeing(r.camera_points("head", since), c.confirm_dist)
        if raw > c.confirm_hits and v is not None:
            ctx.confirmed = v
            return None
        if raw > last_raw:
            last_raw = raw
            deadline = min(max(deadline, t + c.confirm_time), c.confirm_max)
        if v is not None and v.generation == g0:
            near = np.linalg.norm(_odom3(r, v) - p0) < c.confirm_dist
            if v.n - n0 >= c.confirm_hits and near:
                ctx.confirmed = v
                return None
            # both cameras saw it at the same spot (one false positive in each, agreeing, is
            # unlikely): the head during this window, the gripper camera within confirm_max
            if near and v.n > n0 and v.seen_by("head", t) and v.seen_by("gripper", c.confirm_max):
                ctx.confirmed = v
                return None
            if v.n > last_n and near:
                last_n = v.n
                deadline = min(max(deadline, t + c.confirm_time), c.confirm_max)
        yield
        t += r.dt
    more = 0 if v is None or v.generation != g0 else v.n - n0
    ctx.rejected_all.append(np.array(p0, float))
    ctx.note("REJECT", f"a sighting at {np.round(p0, 2).tolist()} (odom) was seen {more} more time(s) "
                       f"in {t:.1f} s, {last_raw} head measurements agreeing: not the bottle")
    r.forget_bottle()
    return p0


def on_robot(p):
    """Is a base-frame point inside the robot's own footprint (+5 cm, any height)? The bottle
    can't be there (holding it, it's in the gripper, outside)."""
    from water_bottle_robot.perception.occupancy import FOOTPRINT
    x0, x1, y0, y1 = FOOTPRINT
    return x0 - 0.05 <= p[0] <= x1 + 0.05 and y0 - 0.05 <= p[1] <= y1 + 0.05


def _sighting(ctx, rejected):
    """True if the localizer reports something that isn't at a rejected spot (those it forgets)
    and isn't on the robot itself."""
    r, c = ctx.robot, ctx.cfg
    v = r.bottle()
    if v is None:
        return False
    if on_robot(v.position):
        ctx.note("REJECT", f"a sighting at {np.round(v.position, 2).tolist()} (base frame) is on the robot itself")
        r.forget_bottle()
        return False
    if any(np.linalg.norm(_odom3(r, v) - q) < 2 * c.confirm_dist for q in rejected):
        r.forget_bottle()
        return False
    return True


def _sweep_to(ctx, pan, tilt, timeout, rejected):
    """Pan the head to `pan` at sweep speed. At a sighting the head stops and it's confirmed
    (_confirm); a false one is forgotten and the sweep carries on. Returns True when confirmed,
    False when the head gets there without one."""
    r, c = ctx.robot, ctx.cfg
    r.move("head_tilt", float(tilt), c.saccade_speed)
    r.move("head_pan", float(pan), c.sweep_speed)
    r.send()
    t = 0.0
    while t < timeout:
        if _sighting(ctx, rejected):
            r.move("head_pan", r.joint("head_pan"), 2.0)      # stop here: it's in view
            r.send()
            bad = yield from _confirm(ctx)
            if bad is None:
                return True
            rejected.append(bad)
            r.move("head_pan", float(pan), c.sweep_speed)    # carry on to the end
            r.send()
        if abs(r.joint("head_pan") - pan) < 0.03 and abs(r.joint("head_tilt") - tilt) < 0.05:
            return False
        yield
        t += r.dt
    return False


def search_sweep(ctx: Ctx):
    """Continuous search: pan the head steadily across its range while the localizer runs on
    every frame (~15 Hz); stop at a sighting and confirm it (debounce) before calling it found.
    Per base heading: from where the head points to the nearer end of the range, then back
    across all of it (the head can't wrap around: its cables); one row per tilt."""
    r, c = ctx.robot, ctx.cfg
    rejected = []
    # the head may already be looking at it: give the localizer a moment to say so before the
    # sweep turns the head away (on the robot the first run swept away from a bottle in view)
    t = 0.0
    while t < c.search_first_look:
        if _sighting(ctx, rejected):
            bad = yield from _confirm(ctx)
            if bad is None:
                return True
            rejected.append(bad)
        yield
        t += r.dt
    ctx.phase("SEARCH")
    lo, hi = c.search_pan_range
    full = (hi - lo) / c.sweep_speed + 3.0
    ctx.track = False
    try:
        for turn in range(c.search_base_turns + 1):
            if turn:
                ctx.note("SEARCH_TURN", f"turning the base {math.degrees(2 * math.pi / (c.search_base_turns + 1)):.0f} deg")
                r.turn_base(2 * math.pi / (c.search_base_turns + 1), c.turn_speed)
                yield from ctx.settle()
                if _sighting(ctx, rejected):
                    bad = yield from _confirm(ctx)
                    if bad is None:
                        return _found(ctx, "(after the turn)")
                    rejected.append(bad)
            for k, tilt in enumerate(c.sweep_tilts):
                here = min(max(r.joint("head_pan"), lo), hi)
                ends = (lo, hi) if here - lo < hi - here else (hi, lo)     # nearer end first
                for end in ends:
                    if (yield from _sweep_to(ctx, end, tilt, full, rejected)):
                        return _found(ctx, f"(sweep, tilt {tilt:.2f})")
                # sweeps go one way at each tilt, so the next row continues from this end
    finally:
        ctx.track = True
    return False


def search_grid(ctx: Ctx):
    """Scan with the head until the bottle is seen (stop and look at each pose). Returns True if found."""
    r, c = ctx.robot, ctx.cfg
    if r.bottle() is not None:
        return True
    ctx.phase("SEARCH")
    ctx.track = False
    try:
        for turn in range(c.search_base_turns + 1):
            if turn:
                ctx.note("SEARCH_TURN", f"turning the base {math.degrees(2 * math.pi / (c.search_base_turns + 1)):.0f} deg")
                r.turn_base(2 * math.pi / (c.search_base_turns + 1), c.turn_speed)
                yield from ctx.settle()
            for i, tilt in enumerate(c.search_tilts):
                # nearest-first: start where the head points and fan out to both sides
                pans = np.arange(c.search_pan_range[0], c.search_pan_range[1] + 1e-6, c.search_pan_step)
                here = r.joint("head_pan")
                pans = sorted(pans, key=lambda a: abs(a - here))
                for pan in pans:
                    r.move("head_pan", float(pan), 2.0)
                    r.move("head_tilt", float(tilt), c.saccade_speed)
                    yield from ctx.settle(5.0)
                    yield from ctx.pause(c.search_dwell)
                    if r.bottle() is not None:
                        v = r.bottle()
                        ctx.note("FOUND", f"at {np.round(v.position, 2).tolist()} (base frame) by {list(v.sources)}")
                        return True
    finally:
        ctx.track = True
    return False


def localize(ctx: Ctx, sigma=None, timeout=None, need=None):
    """Look at the bottle until its estimate is within `sigma` (m, horizontal).
    need: a camera that must have seen it recently. Returns the BottleView or None."""
    r, c = ctx.robot, ctx.cfg
    sigma = c.localize_sigma if sigma is None else sigma
    timeout = c.localize_timeout if timeout is None else timeout
    t, k = 0.0, 0
    while t < timeout:
        v = r.bottle()
        if k % max(1, int(0.2 / r.dt)) == 0:
            ctx.aim()                            # on it, or on its last known spot until it's seen again
        k += 1
        if v is not None and v.ok(max_sigma=sigma, max_age=0.8) and (need is None or v.seen_by(need)):
            return v
        yield
        t += r.dt
    return None


def grasp_arm_for(kin, lim, p):
    """Arm extension that puts the bottle axis grasp_depth into the gripper."""
    return kin.gy0 - p[1] + lim.grasp_depth


def to_odom(pose, p):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return x + c * p[0] - s * p[1], y + s * p[0] + c * p[1]


def travel_lift(ctx: Ctx):
    """Lift for the travel pose: the gripper's lowest point (fingertips; the bottom of the bottle
    when holding one) at travel_clear_z."""
    c, kin, lim = ctx.cfg, ctx.cfg.kin, ctx.cfg.lim
    below = c.grasp_frac * c.bottle_height if ctx.holding else lim.finger_below   # under the grasp point
    return min(c.travel_clear_z - (kin.gz0 - below), kin.lift_max - 0.05)


def wrist_folded(r):
    return abs(r.joint("wrist_yaw")) > 0.5        # Hello Robot's stow (pi) or the old travel pose (4.0)


def straighten_wrist(ctx: Ctx):
    """Wrist straight out (yaw, pitch, roll 0). If it starts folded in, this is the only swing in
    the whole task: arm out swing_arm first (at arm 0 the gripper hits the lift's rail), lift no
    higher than unfold_lift_max (above it the gripper can hit the head)."""
    r, c, lim = ctx.robot, ctx.cfg, ctx.cfg.lim
    if wrist_folded(r):
        ctx.note("UNFOLD", "wrist starts folded in: swinging it out once, arm out first")
        r.move("arm", max(c.swing_arm, r.joint("arm")), lim.arm_speed)
        if r.joint("lift") > lim.unfold_lift_max:
            r.move("lift", lim.unfold_lift_max, lim.lift_speed)
        yield from ctx.settle()
    elif abs(r.joint("wrist_pitch")) < 0.05 and abs(r.joint("wrist_roll")) < 0.05 \
            and abs(r.joint("wrist_yaw")) < 0.05:
        return
    r.move("wrist_yaw", 0.0, lim.wrist_speed)
    r.move("wrist_pitch", 0.0, lim.wrist_speed)
    r.move("wrist_roll", 0.0, lim.wrist_speed)
    yield from ctx.settle()


def stow_for_driving(ctx: Ctx):
    """Travel pose before the base moves: wrist straight out, arm in, lift high (travel_lift), gripper
    closed unless it holds the bottle. Going up, the arm comes in at the same time; going down, the
    arm comes in first (it's above the table at the grasp height, so it can always pull straight back)."""
    r, lim = ctx.robot, ctx.cfg.lim
    lift = travel_lift(ctx)
    if not wrist_folded(r) and abs(r.joint("wrist_pitch")) < 0.1 and r.joint("arm") < 0.02 \
            and abs(r.joint("lift") - lift) < 0.03:
        return
    ctx.note("STOW", f"travel pose: wrist straight, arm in, lift {lift:.2f} m"
                     + (" (holding the bottle)" if ctx.holding else ""))
    yield from straighten_wrist(ctx)
    r.move("arm", 0.0, lim.arm_speed)
    if lift < r.joint("lift") - 0.01:
        yield from ctx.settle()
    r.move("lift", lift, lim.lift_speed)
    yield from ctx.settle()
    if not ctx.holding:                 # close only with the arm in: never on the bottle by accident
        yield from close_empty(ctx)


def release_open(robot, cfg: PickupConfig = PickupConfig(), res: Result = None):
    """Let go of the bottle: open the gripper where it is. Nothing else moves (hold the bottle)."""
    res = res if res is not None else Result()
    ctx = Ctx(robot, cfg, res)
    ctx.track = False
    ctx.phase("RELEASE", "opening the gripper")
    robot.set_gripper("open")
    yield from ctx.wait(robot.wait_gripper())
    res.ok, res.reason = True, "gripper open"
    return res


def release_stow(robot, cfg: PickupConfig = PickupConfig(), res: Result = None):
    """After release_open, once the bottle is taken: the travel pose (wrist straight, arm in, lift
    high, gripper closed with the arm in), as at the start of a pickup."""
    res = res if res is not None else Result()
    ctx = Ctx(robot, cfg, res)
    ctx.track = False
    ctx.phase("STOW")
    yield from stow_for_driving(ctx)
    if robot.joint("arm") < 0.05 and getattr(robot, "grip_cmd", None) != "closed":
        yield from close_empty(ctx)           # already in the travel pose: still close the open gripper
    res.ok, res.reason = True, "stowed"
    return res


def hand_over(ctx: Ctx, grasp_arm):
    """Hold the bottle out to the robot's right, at the height it carries it, and let go only when a
    person tugs on it (the handoff's give_bottle). Then pull in and stow. True once handed over;
    False if nobody took it in handover_timeout (it keeps it, arm in)."""
    r, c, lim = ctx.robot, ctx.cfg, ctx.cfg.lim
    ctx.track = False
    reach = min(c.handover_arm, grasp_arm)
    ctx.phase("HANDOVER", f"holding the bottle out (arm {reach:.2f} m, robot's right): take it with a gentle pull")
    given = yield from give_bottle(r, lim, ctx.res, reach, timeout=c.handover_timeout)
    ctx.holding = not given
    r.move("arm", 0.0, lim.arm_speed)
    yield from ctx.settle()
    if given:
        ctx.phase("STOW")
        yield from stow_for_driving(ctx)      # closes the empty gripper with the arm in
    return given


def give(robot, cfg: PickupConfig = PickupConfig(), res: Result = None):
    """Hand over a bottle the robot is already holding (e.g. carried back from the fountain): hold it
    out to the robot's right and let go when someone tugs on it (hand_over). No search, no base
    motion. res.ok once handed over; if nobody takes it in handover_timeout it keeps it, arm in."""
    res = res if res is not None else Result()
    ctx = Ctx(robot, cfg, res)
    ctx.track = False
    ctx.holding = True
    given = yield from hand_over(ctx, cfg.handover_arm)
    res.ok, res.reason = (True, "handed over") if given else (False, "nobody took the bottle (kept it)")
    return res


def close_empty(ctx: Ctx):
    """Close the gripper on nothing and remember its effort: the grasp check's reference."""
    r = ctx.robot
    r.set_gripper("closed")
    yield from ctx.wait(r.wait_gripper())
    yield from ctx.pause(0.3)
    e = yield from _gripper_effort(ctx)
    if e is not None:
        ctx.grip_empty_effort = e
        ctx.note("GRIP_REF", f"gripper effort closed on nothing: {e:.1f}")


def drive_route(ctx: Ctx, waypoints, final):
    """Turn to face each point and drive straight to it; at the end turn to final[2]."""
    r, c = ctx.robot, ctx.cfg
    yield from stow_for_driving(ctx)
    for wx, wy in list(waypoints) + [final[:2]]:
        x, y, yaw = r.base_pose()
        dist = math.hypot(wx - x, wy - y)
        if dist < 0.02:
            continue
        face = math.atan2(wy - y, wx - x)
        turn = (face - yaw + math.pi) % (2 * math.pi) - math.pi
        if abs(turn) > math.radians(1):
            r.turn_base(turn, c.turn_speed)
            yield from ctx.settle()
        x, y, yaw = r.base_pose()
        r.translate_base(math.hypot(wx - x, wy - y), c.drive_speed)
        yield from ctx.settle(40.0)
    x, y, yaw = r.base_pose()
    turn = (final[2] - yaw + math.pi) % (2 * math.pi) - math.pi
    if abs(turn) > math.radians(1):
        r.turn_base(turn, c.turn_speed)
        yield from ctx.settle()


def survey(ctx: Ctx, v):
    """Look around the bottle (and down toward the floor in between) so the obstacle map has
    the table and anything on the way, before planning a route."""
    r, c = ctx.robot, ctx.cfg
    ctx.note("SURVEY", "mapping around the bottle")
    r.clear_obstacle_map()              # fresh: people who walked by earlier aren't still in the way
    ctx.track = False
    try:
        # quick jumps between still looks (depth is blurred while the head moves too): a 3 x 2 grid
        # around the bottle, in a snake order so no jump is long
        pan0, tilt0 = r.joint("head_pan"), r.joint("head_tilt")
        for k, dt in enumerate((0.0, -0.35)):
            for dp in ((-0.5, 0.0, 0.5) if k == 0 else (0.5, 0.0, -0.5)):
                pan = min(max(pan0 + dp, HEAD_PAN[0] + 0.05), HEAD_PAN[1] - 0.05)
                r.move("head_pan", pan, c.saccade_speed)
                r.move("head_tilt", tilt0 + dt, c.saccade_speed)
                yield from ctx.settle(4.0)
                yield from ctx.pause(c.survey_dwell)
    finally:
        ctx.track = True
    r.look_at(v.position)
    yield from ctx.settle(4.0)


def drive_smooth(ctx: Ctx, path):
    """Follow a base_path.Path with base velocities, the head on the bottle."""
    from water_bottle_robot.manipulation.base_path import PathAborted, follow_path
    r, c = ctx.robot, ctx.cfg
    ctx.note("PATH", path.describe())
    yield from stow_for_driving(ctx)
    try:
        err, err_yaw = yield from ctx.wait(follow_path(r, path, c.drive_speed, c.turn_speed))
    except PathAborted as e:
        raise TaskFailed(f"stopped on the way to the bottle: {e}")
    ctx.note("ARRIVED", f"{err * 100:.1f} cm, {math.degrees(err_yaw):.1f} deg from the grasp pose")


def navigate_to_staging(ctx: Ctx, grid, b, pose, reach, z):
    """No clear curve from here (the bottle is around or across a table): let the robot's
    navigation stack (Nav2) take it to a staging pose the curve CAN start from
    (navigation/approach.py), then look back at the bottle. Returns True if the base moved."""
    from water_bottle_robot.manipulation.base_path import plan_smooth_path
    from water_bottle_robot.navigation.approach import choose_staging
    from water_bottle_robot.perception.occupancy import grasp_pose_for
    r = ctx.robot
    goals = [g for g in (grasp_pose_for(b, math.radians(k * 15), reach[0]) for k in range(24)) if grid.free_footprint(*g)]
    st = choose_staging(grid, goals, pose, lambda p: plan_smooth_path(grid, b, p, reach) is not None) if goals else None
    if st is None:
        ctx.note("NO_STAGING", "no clear spot to start the curve from that navigation can reach")
        return False
    ctx.note("NAVIGATE", st.describe())
    yield from stow_for_driving(ctx)
    ok, why = yield from ctx.wait(r.navigate_to(*st.pose))
    p = r.base_pose()
    c, s = math.cos(p[2]), math.sin(p[2])
    r.look_at((c * (b[0] - p[0]) + s * (b[1] - p[1]), -s * (b[0] - p[0]) + c * (b[1] - p[1]), z))  # may be out of view
    yield from ctx.settle(4.0)
    moved = math.hypot(p[0] - pose[0], p[1] - pose[1])
    off = math.hypot(p[0] - st.pose[0], p[1] - st.pose[1])
    ctx.note("STAGED" if ok else "NAV_FAILED", f"{why or 'arrived'}: {off * 100:.0f} cm from the staging pose, moved {moved:.2f} m")
    return ok or moved > 0.1


def place_base_mapped(ctx: Ctx, v, grid):
    """Plan a clear way to a grasp pose with the obstacle map (any side of a table): one smooth
    curve if the robot drives by velocity and one is clear, else turn-drive-turn with at most
    one waypoint (that also gets AROUND a table). Returns True if it drove, False if there's
    no clear way (caller falls back)."""
    from water_bottle_robot.manipulation.base_path import plan_smooth_path
    from water_bottle_robot.perception.occupancy import plan_base_route
    r, c, kin, lim = ctx.robot, ctx.cfg, ctx.cfg.kin, ctx.cfg.lim
    yield from survey(ctx, v)
    v = r.bottle() or v
    grid = r.obstacle_map() or grid            # the survey's fresh map, if the robot has one by now
    pose = r.base_pose()
    b = to_odom(pose, v.position)
    arms = [c.reach_arm] + [a for a in c.place_arms if a != c.reach_arm]
    reach = [-(kin.gy0 - a + lim.grasp_depth) for a in arms]     # base center -> bottle along -y
    if c.smooth_place and r.drives_velocity:
        path = plan_smooth_path(grid, b, pose, reach)
        if path is not None:
            yield from drive_smooth(ctx, path)
            return True
        if c.nav_stage and getattr(r, "navigates", False):
            if (yield from navigate_to_staging(ctx, grid, b, pose, reach, v.position[2])):
                return True                      # place_base re-surveys and plans the curve from there
        ctx.note("NO_PATH", "no clear smooth curve: trying turn-drive-turn")
    route = plan_base_route(grid, b, pose, reach)
    if route is None:
        ctx.note("NO_ROUTE", "the obstacle map shows no clear spot to grasp from: going straight")
        return False
    wps, final = route
    ctx.note("ROUTE", f"{len(wps)} waypoint(s) to ({final[0]:.2f}, {final[1]:.2f}), "
                      f"heading {math.degrees(final[2]):.0f} deg")
    yield from drive_route(ctx, wps, final)
    return True


def place_base(ctx: Ctx):
    """Move the base so the bottle is on the arm's line with the arm needing ~reach_arm."""
    r, c, kin, lim = ctx.robot, ctx.cfg, ctx.cfg.kin, ctx.cfg.lim
    ctx.phase("PLACE_BASE")
    v = yield from localize(ctx)
    if v is None:
        v = _remembered(ctx, "couldn't localize the bottle well enough to plan")
    p = v.position
    rho_for0 = lambda a: math.hypot(kin.gx, kin.gy0 - a + lim.grasp_depth)   # noqa: E731
    in_band = rho_for0(c.reach_band[0]) <= math.hypot(p[0], p[1]) <= rho_for0(c.reach_band[1])
    grid = r.obstacle_map() if c.use_map else None
    if grid is not None:
        for _ in range(3):                     # a drive can fall short (blocked, slipping): re-plan
            if in_band:
                break
            drove = yield from place_base_mapped(ctx, v, grid)
            v = yield from localize(ctx)
            if v is None:
                v = _remembered(ctx, "not seen after driving")
            p = v.position
            in_band = rho_for0(c.reach_band[0]) <= math.hypot(p[0], p[1]) <= rho_for0(c.reach_band[1])
            if not drove:
                break
        if not in_band:
            # the map has no clear spot: only drive straight at it if the map says that's clear
            pose = r.base_pose()
            b = to_odom(pose, p)
            face = math.atan2(b[1] - pose[1], b[0] - pose[0])
            reach = math.hypot(kin.gx, kin.gy0 - c.reach_arm + lim.grasp_depth)
            goal = (b[0] - reach * math.cos(face), b[1] - reach * math.sin(face))
            if not grid.free_path(pose, goal):
                drive = math.hypot(p[0], p[1]) - reach
                if not _straight_clear(ctx, p, drive):
                    raise TaskFailed("no clear way to get next to the bottle (the obstacle map is blocked, "
                                     "and the lidar doesn't show the straight way clear either)")
                ctx.note("LIDAR_CLEAR", f"the head's map shows no route; the lidar shows the straight "
                                        f"{drive:.2f} m to the bottle clear: driving straight")
    rho = math.hypot(p[0], p[1])
    # radius at which the bottle sits on the arm's line with arm = a
    rho_for = lambda a: math.hypot(kin.gx, kin.gy0 - a + lim.grasp_depth)   # noqa: E731
    lo, hi = rho_for(c.reach_band[0]), rho_for(c.reach_band[1])
    if not (lo <= rho <= hi):
        # no map: turn to face it, drive so it ends up at the preferred radius, (then turn below)
        face = math.atan2(p[1], p[0])
        drive = rho - rho_for(c.reach_arm)
        ctx.note("DRIVE", f"bottle {rho:.2f} m away: face it ({math.degrees(face):+.0f} deg), drive {drive:+.2f} m")
        yield from stow_for_driving(ctx)
        r.turn_base(face, c.turn_speed)
        yield from ctx.settle()
        r.translate_base(drive, c.drive_speed)
        yield from ctx.settle(30.0)
        v = yield from localize(ctx)
        if v is None:
            v = _remembered(ctx, "not seen after driving")
        p = v.position
    turn = plan_turn(p[:2], kin)
    if turn is None:
        raise TaskFailed("bottle is on top of the robot?")
    if abs(turn) > math.radians(1.0):
        ctx.note("TURN", f"{math.degrees(turn):+.0f} deg to put it on the arm's line")
        if abs(turn) > math.radians(10):
            yield from stow_for_driving(ctx)          # an unfolded gripper sweeps a ~0.6 m circle
        r.turn_base(turn, c.turn_speed)
        yield from ctx.settle()
    v = yield from localize(ctx)
    if v is None:
        v = _remembered(ctx, "not seen after turning")
    return v


def grasp_height(ctx: Ctx, v):
    """Where to grasp (m, base frame z)."""
    c, lim = ctx.cfg, ctx.cfg.lim
    mid = v.position[2]                     # the estimate is the middle of the bottle (axis point)
    bottom = mid - c.bottle_height / 2
    if c.scenario == "handoff" and c.hand_top_above_bottom is not None:
        z = bottom + c.hand_top_above_bottom + c.hand_clearance
    else:
        z = bottom + c.grasp_frac * c.bottle_height
    # fingertips (finger_below under the grasp point) must clear the support; stay below the shoulder
    z = max(z, bottom + lim.finger_below + 0.015)
    z = min(z, bottom + c.bottle_height - lim.top_margin)
    return z


def prepare_arm(ctx: Ctx, lift):
    """Lift to the grasp height and open, together. The wrist is already straight (travel pose),
    so nothing swings near the bottle or the mast. Coming down from the travel height with the arm
    in keeps the fingertips above the table (the grasp height is above it)."""
    r, lim = ctx.robot, ctx.cfg.lim
    ctx.phase("PREPARE", f"lift {lift:.2f}")
    yield from straighten_wrist(ctx)
    r.set_gripper("open")
    r.move("lift", lift, lim.lift_speed)
    yield from ctx.settle()
    yield from ctx.wait(r.wait_gripper())


def _check(ctx, v, gen):
    """Raise if the estimate can't be acted on any more. Returns (position, grasp arm, side error)."""
    kin, lim, c = ctx.cfg.kin, ctx.cfg.lim, ctx.cfg
    if v is None or v.age > 1.5:
        raise BottleLost("lost the bottle during the reach")
    if v.generation != gen:
        raise BottleLost("the bottle moved (the tracker re-locked on a new spot): re-planning")
    p = v.position
    target = grasp_arm_for(kin, lim, p)
    if not (lim.arm_reach_min - 0.03 <= target <= kin.arm_max - lim.arm_headroom):
        raise BottleLost(f"grasp needs arm {target:.2f} m: re-placing the base")
    side = p[0] - kin.gx
    if abs(side) > c.side_fix_max:
        raise BottleLost(f"{side * 100:+.0f} cm off the arm's line: re-placing the base")
    return p, target, side


def line_up(ctx, gen, side_tol, note=""):
    """Fix the side error (base) and the height (lift) with the arm held still."""
    r, c, kin, lim = ctx.robot, ctx.cfg, ctx.cfg.kin, ctx.cfg.lim
    for _ in range(3):
        v = _reach_view(ctx, gen)
        p, target, side = _check(ctx, v, gen)
        lift = grasp_height(ctx, v) - kin.gz0
        moved = False
        if abs(side) > side_tol:
            ctx.note("SIDE_FIX", f"{side * 100:+.1f} cm{note}")
            r.translate_base(side, 0.03)
            moved = True
        if abs(lift - r.joint("lift")) > c.lift_tol:
            ctx.note("LIFT_FIX", f"{(lift - r.joint('lift')) * 100:+.1f} cm{note}")
            r.move("lift", lift, lim.lift_speed)
            moved = True
        if not moved:
            return
        yield from ctx.settle()
        yield from ctx.pause(0.4)              # a fresh look after moving


def gripper_look(ctx: Ctx, gen, planned):
    """Before acting on a head-only estimate up close: arm out to gripper_look_back short of the
    planned grasp (fingers open, the bottle still well clear), and give the gripper camera a moment
    to see it. Robot 3061: at the grasp pose the head's view was partly behind the gripper, its
    estimate 8 cm off, and a good reach was refused before the gripper camera got a look."""
    r, c, lim = ctx.robot, ctx.cfg, ctx.cfg.lim
    _reach_view(ctx, gen)
    if ctx.gripper_saw:
        return
    look = planned - c.gripper_look_back
    if look <= r.joint("arm") + 0.02:
        return
    ctx.note("GRIPPER_LOOK", f"arm out to {look:.2f} m for the gripper camera's view")
    r.move("arm", look, lim.arm_speed)
    yield from ctx.settle()
    t = 0.0
    while t < c.final_wait and not ctx.gripper_saw:
        _reach_view(ctx, gen)
        yield
        t += r.dt
    if not ctx.gripper_saw:
        ctx.note("GRIPPER_LOOK", "the gripper camera doesn't see it from there: going on the earlier estimate")


def reach(ctx: Ctx, v0):
    """Closed-loop reach, as ONE smooth motion:
      0. no gripper-camera view yet: the arm partway out for one (gripper_look);
      1. line up the base (side) and the lift;
      2. a single continuous extension to the pre-grasp, its target updated on the fly
         from the gripper camera, else the estimate from before the arm moved (_reach_view);
      3. at the pre-grasp: a last look (the gripper camera now dominates), a small correction
         only if needed, then the slow final approach.
    Returns the arm extension of the grasp."""
    r, c, kin, lim = ctx.robot, ctx.cfg, ctx.cfg.kin, ctx.cfg.lim
    planned = grasp_arm_for(kin, lim, v0.position)
    gen = v0.generation
    ctx.phase("REACH", f"arm target {planned:.3f}")
    yield from gripper_look(ctx, gen, planned)
    yield from line_up(ctx, gen, c.side_tol)
    p, target, side = _check(ctx, _reach_view(ctx, gen), gen)
    aim = target - lim.pregrasp_standoff
    r.move("arm", aim, lim.arm_speed)
    t = 0.0
    while abs(r.joint("arm") - aim) > 0.006:
        yield from ctx.wait(r.wait(0.25))
        t += 0.25
        if t > 25.0:
            raise TaskFailed("the arm didn't get to the pre-grasp (blocked?)")
        p, target, side = _check(ctx, _reach_view(ctx, gen), gen)
        # re-aim smoothly: blend in the new estimate (one noisy update doesn't jerk the arm) and
        # never back up mid-extension: if it says "shorter", stop where we are (we stop 8 cm
        # short of the bottle anyway; the final approach uses the precise close-up estimate)
        new = 0.6 * aim + 0.4 * (target - lim.pregrasp_standoff)
        new = max(new, r.joint("arm"))
        if abs(new - aim) > 0.01:
            aim = new
            r.move("arm", aim, lim.arm_speed)
    yield from ctx.settle()
    # at the pre-grasp: the gripper camera should have it now; wait for a precise estimate
    ctx.phase("FINAL", "")
    v = yield from localize(ctx, sigma=c.final_sigma, timeout=c.final_wait, need="gripper")
    _reach_view(ctx, gen)                         # (notes whether the gripper camera has it)
    if v is None and not ctx.gripper_saw:
        if ctx.ref_remembered:
            raise BottleLost("the gripper camera never saw the bottle at its remembered spot: not grasping blind")
        ctx.note("FINAL_BLIND", "gripper camera didn't confirm; going on the estimate from before the reach")
    yield from line_up(ctx, gen, c.final_side_tol, " (final)")
    p, target, side = _check(ctx, _reach_view(ctx, gen), gen)
    ctx.note("APPROACH", f"arm -> {target:.3f} (planned {planned:.3f})")
    r.move("arm", target, lim.arm_approach_speed)
    yield from ctx.settle()
    return target


def _gripper_effort(ctx, n=6):
    """Mean |gripper effort| over a few ticks, or None if the robot doesn't report it."""
    r, vals = ctx.robot, []
    for _ in range(n):
        e = r.gripper_effort()
        if e is None:
            return None
        vals.append(abs(e))
        yield
    return float(np.mean(vals))


def _head_view(ctx, seconds):
    """Median of the head camera's OWN measurements over the next `seconds` (base frame), or None."""
    r = ctx.robot
    t0 = r.now()
    yield from ctx.pause(seconds)
    pts = r.camera_points("head", t0)
    return (np.median(np.array(pts), 0), len(pts)) if len(pts) >= ctx.cfg.verify_min_views else (None, len(pts))


def grasp_and_verify(ctx: Ctx, arm_grasp):
    """Close and check we have it, from evidence measured in THIS run (no absolute thresholds that
    depend on the bottle or the light):
      vision  the head camera's own measurements just after closing vs just after lifting
              verify_lift: held, the bottle rose with the gripper; missed, it stayed. Both views
              share the head's biases (fingers hiding part of the band shift the width-based
              distance and the height, which made the old check -- head after vs fused estimate
              before -- fail every real grasp), so the difference is trustworthy.
      effort  the gripper's effort closed on the bottle vs closed on nothing (measured when it
              closed for the travel pose): squeezing a bottle takes more.
    Vision decides when it's clear; else the effort; else the robot's own holding sense; else
    it's taken as held (logged as unverified)."""
    r, c, lim = ctx.robot, ctx.cfg, ctx.cfg.lim
    senses = getattr(r, "senses_holding", True)
    ctx.phase("GRASP")
    v0 = r.bottle()
    # the head looks at the bottle and holds still for the whole check
    ctx.track = False
    try:
        if v0 is not None:
            r.look_at(np.array(v0.position) + np.array([0.0, 0.0, c.verify_lift / 2]))
        r.set_gripper("closed")
        yield from ctx.wait(r.wait_gripper())
        yield from ctx.pause(0.3)
        eff = yield from _gripper_effort(ctx)
        if senses and not r.gripper_holding():
            return False, "gripper closed on nothing"
        if c.scenario == "handoff":
            return True, ""
        if not c.grasp_check_vision and senses:
            ctx.note("VERIFY", "gripper only: the fingers stopped on something")
            return True, ""
        before, nb = yield from _head_view(ctx, c.verify_look)
        lift0 = r.joint("lift")
        r.move("lift", lift0 + c.verify_lift, lim.lift_speed * 0.5)
        yield from ctx.settle()
        after, na = yield from _head_view(ctx, c.verify_look)
    finally:
        ctx.track = True
    if senses and not r.gripper_holding():
        return False, "bottle slipped out when lifted"
    # --- vision
    vision, vtxt = None, f"head views {nb}/{na}"
    if before is not None and after is not None:
        rose = float(after[2] - before[2])
        shift = float(np.hypot(*(after[:2] - before[:2])))
        vtxt = f"head: rose {rose * 100:+.1f} cm of {c.verify_lift * 100:.0f}, moved {shift * 100:.1f} cm sideways"
        if rose >= c.verify_rise_frac * c.verify_lift and shift < c.verify_max_shift:
            vision = True
        elif rose < 0.5 * c.verify_rise_frac * c.verify_lift:
            vision = False
    # --- gripper effort, against closing on nothing earlier in this run
    effort, etxt = None, "effort: no empty-close reference"
    if eff is not None and ctx.grip_empty_effort is not None:
        d = eff - ctx.grip_empty_effort
        etxt = f"effort {eff:.1f} vs {ctx.grip_empty_effort:.1f} empty ({d:+.1f})"
        if d >= c.grip_effort_margin:
            effort = True
        elif d < 0.3 * c.grip_effort_margin and c.grip_effort_rejects:
            effort = False
    elif eff is not None:
        etxt = f"effort {eff:.1f} (no empty-close reference)"
    ctx.note("VERIFY", f"{vtxt}; {etxt}")
    for verdict, name in ((vision, "the head camera"), (effort, "the gripper effort")):
        if verdict is not None:
            if verdict:
                return True, ""
            return False, f"{name} says it's not in the gripper ({vtxt}; {etxt})"
    if senses:
        return (True, "") if r.gripper_holding() else (False, "gripper closed on nothing")
    if c.grasp_if_unsure:
        ctx.note("UNVERIFIED", "neither the cameras nor the effort could tell: going on as if held")
        return True, ""
    return False, "couldn't confirm the grasp (no head-camera or effort verdict)"


def back_off(ctx: Ctx):
    r, lim = ctx.robot, ctx.cfg.lim
    ctx.phase("BACK_OFF")
    r.set_gripper("open")
    yield from ctx.wait(r.wait_gripper())
    r.move("arm", max(0.0, r.joint("arm") - 0.12), lim.arm_approach_speed)
    yield from ctx.settle()


def pickup(robot, cfg: PickupConfig = PickupConfig(), res: Result = None):
    """The whole task: search -> place the base -> reach -> grasp (+ retries) -> lift and pull in."""
    res = res if res is not None else Result()
    ctx = Ctx(robot, cfg, res)
    lim = cfg.lim
    ctx.phase("START")
    # a bottle the localizer remembers from an earlier run doesn't count: it must be seen now
    # (on the robot a stale false sighting made a full run skip the search altogether)
    robot.forget_bottle()
    yield from stow_for_driving(ctx)          # travel pose first: not searching with the gripper at the floor
    if ctx.grip_empty_effort is None and robot.joint("arm") < 0.05:
        yield from close_empty(ctx)           # already stowed: still measure the empty close once
    found = yield from search(ctx)
    if not found:
        res.ok, res.reason = False, "didn't find the bottle"
        return res
    if cfg.stop_after == "search":
        v = yield from localize(ctx)
        res.ok, res.reason = v is not None, "stopped after search" + ("" if v is not None else " (not localized)")
        if v is not None:
            ctx.note("BOTTLE", f"at {np.round(v.position, 3).tolist()} (base frame), +-{max(v.sigma[:2]) * 100:.1f} cm")
        return res
    for attempt in range(1, cfg.attempts + 1):
        try:
            ctx.ref_remembered = False
            v = yield from place_base(ctx)
            if cfg.stop_after == "place":
                res.ok, res.reason = True, "stopped after placing the base"
                return res
            # the reach's reference: this estimate, taken with the arm still in
            ctx.ref, ctx.ref_view, ctx.gripper_saw = _odom3(robot, v), v, False
            z = grasp_height(ctx, v)
            yield from prepare_arm(ctx, z - cfg.kin.gz0)
            arm = yield from reach(ctx, v)
            if cfg.stop_after == "reach":
                ctx.phase("STOPPED", "at the grasp point, gripper open; pulling back without grasping")
                yield from back_off(ctx)
                yield from stow_for_driving(ctx)
                res.ok, res.reason = True, "stopped after the reach"
                return res
            ok, why = yield from grasp_and_verify(ctx, arm)
            if ok:
                break
            ctx.note("MISS", f"attempt {attempt}: {why}")
            yield from back_off(ctx)
        except TaskFailed as e:
            ctx.note("FAIL", str(e))
            robot.set_gripper("open")
            robot.move("arm", 0.0, lim.arm_speed)
            yield from ctx.settle()
            res.ok, res.reason = False, str(e)
            return res
        except BottleLost as e:
            ctx.note("REPLAN", f"attempt {attempt}: {e}")
            robot.move("arm", 0.0, lim.arm_speed)
            ctx.track = True
            yield from ctx.settle()
            if robot.bottle() is None and ctx.lock is not None:
                yield from ctx.pause(2.0)            # the head on its last known spot: see it again there
            if robot.bottle() is None:
                found = yield from search(ctx)
                if not found:
                    res.ok, res.reason = False, "lost the bottle and couldn't find it again"
                    return res
    else:
        res.ok, res.reason = False, f"no grasp after {cfg.attempts} attempts"
        robot.set_gripper("open")
        robot.move("arm", 0.0, lim.arm_speed)
        yield from ctx.settle()
        return res
    # got it
    if cfg.scenario == "handoff":
        ctx.phase("TAKE")
        yield from ctx.pause(lim.release_wait)
    else:
        ctx.phase("LIFT")
        robot.move("lift", robot.joint("lift") + cfg.lift_clear, 0.05)
        yield from ctx.settle()
    ctx.phase("RETRACT")
    ctx.track = False
    ctx.holding = True
    robot.move("arm", 0.0, lim.arm_speed)
    yield from ctx.settle()
    if getattr(robot, "senses_holding", True) and not robot.gripper_holding():
        res.ok, res.reason = False, "dropped the bottle while pulling it in"
        return res
    if cfg.scenario != "handoff" or cfg.carry:
        ctx.phase("CARRY", "travel pose with the bottle: above table height")
        yield from stow_for_driving(ctx)
    if cfg.handover:
        given = yield from hand_over(ctx, arm)
        if not given:
            res.ok, res.reason = False, "nobody took the bottle (kept it)"
            return res
    ctx.phase("DONE")
    res.ok = True
    return res
