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
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from water_bottle_robot.manipulation.handoff_controller import Kinematics, Limits, Result, plan_turn


class TaskFailed(Exception):
    pass


class BottleLost(Exception):
    pass


@dataclass
class PickupConfig:
    scenario: str = "table"            # table | handoff
    bottle_height: float = 0.27        # m, total (the grasp height is planned from it)
    kin: Kinematics = field(default_factory=Kinematics)
    lim: Limits = field(default_factory=Limits)
    # search
    search_mode: str = "sweep"                   # sweep: pan continuously, stop on the first sighting
                                                 # grid: the old stop-and-look scan
    sweep_speed: float = 0.3                     # rad/s: at 15 Hz a frame every 0.02 rad; the view is
                                                 # ~0.7 rad wide, so a bottle stays in it ~2 s (~35 frames)
    confirm_time: float = 1.2                    # s: a sighting is held still this long to be confirmed...
    confirm_hits: int = 5                        # ...by this many more head measurements...
    confirm_dist: float = 0.10                   # m: ...that stay this close to where it was first seen
    search_first_look: float = 1.0               # s: look where the head points before sweeping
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
    turn_speed: float = 0.4                      # rad/s
    use_map: bool = True                         # plan the base route on the robot's obstacle map, if it has one
    smooth_place: bool = True                    # one curve to the grasp pose, followed on odom (base_path.py),
                                                 # on robots that drive by velocity; else turn-drive-turn
    nav_stage: bool = True                       # no clear curve: navigate (Nav2) to a staging pose it can start
                                                 # from first, on robots that can (navigation/approach.py)
    survey_dwell: float = 0.45                   # s per head pose when mapping around the bottle
    drive_speed: float = 0.12                    # m/s
    # reach (closed loop)
    side_tol: float = 0.01                       # m off the arm's line that we accept (before extending)
    final_side_tol: float = 0.015                # m: at the pre-grasp, only fix bigger errors than this
    carry_lift: float = 0.40                     # m: lift while traveling: gripper ~0.5 m up, below most tables
                                                 # but off the floor and in people's view
    travel_wrist_yaw: float = 4.0                # rad: folded in. The MuJoCo model allows 4.42 but Hello Robot's
                                                 # driver stops at ~4.10, so stay under it. Measured on the model:
                                                 # ~3 cm past the base on the arm side (4.2: 2.5 cm, 3.14: ~6 cm)
    travel_wrist_pitch: float = -0.5
    swing_arm: float = 0.10                      # m: the arm is out at least this far whenever the wrist folds
                                                 # or unfolds: at arm 0 the gripper's swing hits the lift's rail
    side_fix_max: float = 0.06                   # m: bigger side errors -> re-place the base
    final_sigma: float = 0.015                   # m: needed before the blind final approach
    final_wait: float = 2.0                      # s to wait for the gripper camera at the pre-grasp
    lift_tol: float = 0.015                      # m: re-aim the lift during the reach if the height estimate moves more
    # grasp
    grasp_frac: float = 0.40                     # table: grasp at this fraction of the bottle's height
    verify_lift: float = 0.03                    # m: lift this much to check the bottle comes along
    attempts: int = 3
    lift_clear: float = 0.06                     # m: table: lift this much before pulling in
    hand_clearance: float = 0.07                 # handoff: grasp this far above the hand
    hand_top_above_bottom: Optional[float] = None   # handoff: where the hand holds it (m above its bottom)
    stop_after: Optional[str] = None             # "search" | "place" | "reach": stop there (first robot tests)


class Ctx:
    def __init__(self, robot, cfg, res):
        self.robot, self.cfg, self.res = robot, cfg, res
        self.track = True          # keep the head on the bottle while waiting

    def phase(self, name, note=""):
        self.res.phase = name
        self.res.log.append((name, note))

    def note(self, name, note=""):
        self.res.log.append((name, note))

    # waiting that keeps the head on the bottle
    def wait(self, gen, look_every=0.3):
        r = self.robot
        k, n = 0, max(1, int(look_every / r.dt))
        try:
            while True:
                next(gen)
                k += 1
                if self.track and k % n == 0:
                    v = r.bottle()
                    if v is not None:
                        r.look_at(v.position)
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
    return (yield from search_sweep(ctx))


def _found(ctx, how):
    v = ctx.robot.bottle()
    ctx.note("FOUND", f"at {np.round(v.position, 2).tolist()} (base frame) by {list(v.sources)} {how}")
    return True


def _odom3(r, v):
    x, y = to_odom(r.base_pose(), v.position)
    return np.array([x, y, v.position[2]])


def _confirm(ctx):
    """Debounce a sighting: with the head still, the localizer must keep seeing the bottle
    (confirm_hits more head measurements in confirm_time s, in the same track, staying within
    confirm_dist). A one-frame false positive fails this. Returns the position (odom) of a
    rejected sighting, or None if it's confirmed."""
    r, c = ctx.robot, ctx.cfg
    v0 = r.bottle()
    if v0 is None:
        return None
    p0, n0, g0 = _odom3(r, v0), v0.n, v0.generation
    t, v = 0.0, v0
    while t < c.confirm_time:
        v = r.bottle()
        if v is not None and v.generation == g0 and v.n - n0 >= c.confirm_hits \
                and np.linalg.norm(_odom3(r, v) - p0) < c.confirm_dist:
            return None
        yield
        t += r.dt
    more = 0 if v is None or v.generation != g0 else v.n - n0
    ctx.note("REJECT", f"a sighting at {np.round(p0, 2).tolist()} (odom) was seen {more} more time(s) "
                       f"in {c.confirm_time:.1f} s: not the bottle")
    r.forget_bottle()
    return p0


def _sighting(ctx, rejected):
    """True if the localizer reports something that isn't at a rejected spot (those it forgets)."""
    r, c = ctx.robot, ctx.cfg
    v = r.bottle()
    if v is None:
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
    r.move("head_tilt", float(tilt), 2.0)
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
                    r.move("head_tilt", float(tilt), 2.0)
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
    t = 0.0
    while t < timeout:
        v = r.bottle()
        if v is not None:
            r.look_at(v.position)
            if v.ok(max_sigma=sigma, max_age=0.8) and (need is None or v.seen_by(need)):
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


def stow_for_driving(ctx: Ctx):
    """Fold the gripper in before the base moves: unfolded, it sticks out ~0.5 m to the robot's
    right, outside the footprint the planner checks, and catches table legs (seen in sim).
    Same order as stowing elsewhere: close, lift no higher than unfold_lift_max, arm in, fold."""
    r, c, lim = ctx.robot, ctx.cfg, ctx.cfg.lim
    carry = min(c.carry_lift, lim.unfold_lift_max)
    if abs(r.joint("wrist_yaw") - c.travel_wrist_yaw) < 0.1 and r.joint("arm") < 0.03 and abs(r.joint("lift") - carry) < 0.05:
        return
    ctx.note("STOW", f"travel pose: gripper folded in, lift at {carry:.2f} m")
    r.set_gripper("closed")
    yield from ctx.wait(r.wait_gripper())
    folded = abs(r.joint("wrist_yaw") - c.travel_wrist_yaw) < 0.1
    r.move("arm", 0.0 if folded else c.swing_arm, lim.arm_speed)
    r.move("lift", carry, lim.lift_speed)           # a natural carrying height, not the bottom
    yield from ctx.settle()
    if not folded:
        yield from swing_wrist(ctx, c.travel_wrist_yaw, c.travel_wrist_pitch)
    r.move("arm", 0.0, lim.arm_speed)
    yield from ctx.settle()


def swing_wrist(ctx: Ctx, yaw, pitch, roll=0.0):
    """Fold or unfold the gripper with the arm out by swing_arm (extending it first if needed):
    with the arm all the way in, the gripper's swing hits the lift's rail (seen on the robot)."""
    r, c, lim = ctx.robot, ctx.cfg, ctx.cfg.lim
    if r.joint("arm") < c.swing_arm - 0.01:
        r.move("arm", c.swing_arm, lim.arm_speed)
        yield from ctx.settle()
    r.move("wrist_yaw", yaw, lim.wrist_speed)
    r.move("wrist_pitch", pitch, lim.wrist_speed)
    r.move("wrist_roll", roll, lim.wrist_speed)
    yield from ctx.settle()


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
        pan0, tilt0 = r.joint("head_pan"), r.joint("head_tilt")
        for dt in (0.0, -0.3):
            for dp in (-0.5, -0.25, 0.0, 0.25, 0.5):
                r.move("head_pan", pan0 + dp, 2.0)
                r.move("head_tilt", tilt0 + dt, 2.0)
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
        raise BottleLost("couldn't localize the bottle well enough to plan")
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
                raise BottleLost("lost the bottle while driving")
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
                raise TaskFailed("no clear way to get next to the bottle (the obstacle map is blocked)")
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
            raise BottleLost("lost the bottle while driving")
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
        raise BottleLost("lost the bottle after turning")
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
    """Raise (unfold no higher than unfold_lift_max), unfold, open, finish raising."""
    r, lim = ctx.robot, ctx.cfg.lim
    ctx.phase("PREPARE", f"lift {lift:.2f}")
    r.move("arm", ctx.cfg.swing_arm, lim.arm_speed)  # out ~10 cm first: unfolding at arm 0 hits the rail
    r.move("lift", min(lift, lim.unfold_lift_max), lim.lift_speed)
    yield from ctx.settle()
    yield from swing_wrist(ctx, 0.0, 0.0)
    r.set_gripper("open")
    yield from ctx.wait(r.wait_gripper())
    if lift > lim.unfold_lift_max:
        r.move("lift", lift, lim.lift_speed)
        yield from ctx.settle()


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
        v = r.bottle()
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


def reach(ctx: Ctx, v0):
    """Closed-loop reach, as ONE smooth motion:
      1. line up the base (side) and the lift while the arm is still in;
      2. a single continuous extension to the pre-grasp, its target updated on the fly
         from the fused estimate (no stop-and-go);
      3. at the pre-grasp: a last look (the gripper camera now dominates), a small correction
         only if needed, then the slow final approach.
    Returns the arm extension of the grasp."""
    r, c, kin, lim = ctx.robot, ctx.cfg, ctx.cfg.kin, ctx.cfg.lim
    planned = grasp_arm_for(kin, lim, v0.position)
    gen = v0.generation
    ctx.phase("REACH", f"arm target {planned:.3f}")
    yield from line_up(ctx, gen, c.side_tol)
    p, target, side = _check(ctx, r.bottle(), gen)
    aim = target - lim.pregrasp_standoff
    r.move("arm", aim, lim.arm_speed)
    t = 0.0
    while abs(r.joint("arm") - aim) > 0.006:
        yield from ctx.wait(r.wait(0.25))
        t += 0.25
        if t > 25.0:
            raise TaskFailed("the arm didn't get to the pre-grasp (blocked?)")
        p, target, side = _check(ctx, r.bottle(), gen)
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
    if v is None:
        ctx.note("FINAL_BLIND", "gripper camera didn't confirm; going on the fused estimate")
    yield from line_up(ctx, gen, c.final_side_tol, " (final)")
    p, target, side = _check(ctx, r.bottle(), gen)
    ctx.note("APPROACH", f"arm -> {target:.3f} (planned {planned:.3f})")
    r.move("arm", target, lim.arm_approach_speed)
    yield from ctx.settle()
    return target


def grasp_and_verify(ctx: Ctx, arm_grasp):
    """Close and check we have it. Two independent checks, either can fail the grasp:
    the gripper (stopped on something; only if the robot can sense that) and the cameras
    (after a small lift the bottle is where the gripper is, and rose with it)."""
    r, c, kin, lim = ctx.robot, ctx.cfg, ctx.cfg.kin, ctx.cfg.lim
    senses = getattr(r, "senses_holding", True)
    ctx.phase("GRASP")
    v0 = r.bottle()
    r.set_gripper("closed")
    yield from ctx.wait(r.wait_gripper())
    yield from ctx.pause(0.3)
    if senses and not r.gripper_holding():
        return False, "gripper closed on nothing"
    if c.scenario == "handoff":
        return True, ""
    lift0 = r.joint("lift")
    r.move("lift", lift0 + c.verify_lift, 0.05)
    yield from ctx.settle()
    yield from ctx.pause(0.5)
    if senses and not r.gripper_holding():
        return False, "bottle slipped out when lifted"
    # vision: where the cameras see the bottle now (a fresh measurement, not the old estimate).
    # Look where it should be (in the gripper) so the head camera gets a view.
    expect_y = kin.gy0 - arm_grasp + lim.grasp_depth
    # look at the bottle's MIDDLE where it should now be (where it was + the lift): looking at the
    # grasp point puts the gripper itself between the head camera and the bottle
    if v0 is not None:
        expect = np.array(v0.position) + np.array([0.0, 0.0, c.verify_lift])
    else:
        expect = np.array([kin.gx, expect_y, r.joint("lift") + kin.gz0])
    ctx.track = False
    r.look_at(expect)
    t, v = 0.0, None
    try:
        while t < 4.0:
            v = r.bottle()
            if v is not None and v.age < 0.6 and t > 0.8:      # a measurement taken after the lift
                break
            yield
            t += r.dt
    finally:
        ctx.track = True
    if v is None or v.age >= 0.6:
        if senses:
            ctx.note("VERIFY", "no fresh camera view of the bottle: going on the gripper")
            return True, ""
        return False, "couldn't see the bottle to check the grasp"
    off = math.hypot(v.position[0] - kin.gx, v.position[1] - expect_y)
    rose = (v.position[2] - v0.position[2]) if v0 is not None else c.verify_lift
    ctx.note("VERIFY", f"bottle {off * 100:.1f} cm from the gripper, rose {rose * 100:+.1f} cm")
    if off > 0.05 or rose < 0.4 * c.verify_lift:
        return False, f"the cameras say it's not in the gripper ({off * 100:.0f} cm away, rose {rose * 100:+.0f} cm)"
    return True, ""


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
    yield from stow_for_driving(ctx)          # travel pose first: not searching with the gripper at the floor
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
            v = yield from place_base(ctx)
            if cfg.stop_after == "place":
                res.ok, res.reason = True, "stopped after placing the base"
                return res
            z = grasp_height(ctx, v)
            yield from prepare_arm(ctx, z - cfg.kin.gz0)
            arm = yield from reach(ctx, v)
            if cfg.stop_after == "reach":
                ctx.phase("STOPPED", "at the grasp point, gripper open; pulling back without grasping")
                yield from back_off(ctx)
                robot.move("arm", 0.0, lim.arm_speed)
                yield from ctx.settle()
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
            yield from ctx.settle()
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
    robot.move("arm", 0.0, lim.arm_speed)
    yield from ctx.settle()
    if getattr(robot, "senses_holding", True) and not robot.gripper_holding():
        res.ok, res.reason = False, "dropped the bottle while pulling it in"
        return res
    ctx.phase("DONE")
    res.ok = True
    return res
