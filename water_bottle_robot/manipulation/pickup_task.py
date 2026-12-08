"""
Find a water bottle with the cameras and pick it up. Pure logic: it talks to a
PickupRobot (robot_api.py), so the MuJoCo sim and the real robot run the same code.

    res = Result()
    for _ in pickup(robot, PickupConfig(scenario="table"), res): ...   # one yield = one control tick

What it assumes (2026-12-08: the general version got stuck too often on the robot; see
docs/bottle_pickup.md). Outside these it fails with a message saying which one broke:
  * there is ONE bottle (ours), and it doesn't move by itself
  * table: it stands on a table whose top is table_top m high, within edge_margin of the edge
    nearest the robot, within scan_range of the robot (any direction), with clear floor along
    that edge
  * handoff: a person holds it out near the robot and keeps it still

Stages:
  SCAN     one head sweep all the way round at table height (no base turns). Every head
           measurement at a plausible height is kept (odom); the spot with the most agreeing
           ones is the bottle. Nothing: a slower second sweep, then give up
  FIX      look straight at it a moment: the bottle's ONE spot in odom from here on. Losing
           sight of it later (driving, the gripper in the head's way) is expected: the head
           aims at that spot and fresh views refine it. table: the table's edge near it, from
           the head's obstacle map (else: taken to face the robot)
  PARK     table: one smooth curve to the pose alongside the edge with the bottle on the arm's
           line, checked clear on the lidar. handoff: turn to face it, drive, turn
  REACH    lift to the grasp height, extend (the gripper camera refines the spot close up),
           slow final approach
  GRASP    close; verify by vision / gripper effort. A miss: back off, re-park, try again
           (attempts), never back to SCAN: the bottle hasn't moved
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
    # what it may assume (module docstring)
    table_top: tuple = (0.55, 0.85)              # m: table heights it expects. Above ~0.8 the travel pose's
                                                 # gripper (travel_clear_z) would no longer clear the top
    edge_margin: float = 0.20                    # m: the bottle's middle at most this far in from the edge
    hand_z: tuple = (0.55, 1.50)                 # m: handoff: where a held-out bottle's middle can be
    scan_range: float = 2.8                      # m: farthest a sighting may be from the robot
    # SCAN: the head holds still at each view (motion blur at 15 Hz ruins detection), jumps slowly
    saccade_speed: float = 0.8                   # rad/s between views (at 2.0 the real robot's frames shook)
    # all the way round with the head alone: its pan covers 330 deg (-4.04 .. 1.73) and the camera
    # ~42 deg more, so the base never turns to search (blocked turns stopped most runs on 12-05)
    scan_pans: tuple = tuple(np.round(np.linspace(1.70, -4.00, 11), 2))   # rad: 0.57 apart, to the limits
    scan_tilt: float = -0.45                     # rad: from the 1.3 m head, table tops 0.3 m .. the horizon
    look_dwell: float = 0.8                      # s at each view (~12 frames at 15 Hz)
    rescan_pans: tuple = tuple(np.round(np.linspace(1.70, -4.00, 11), 2))
    rescan_tilts: tuple = (-0.45,)               # the slower second sweep: the same row (the camera is ~69 deg
                                                 # tall: it already spans every table height)...
    rescan_dwell: float = 1.8                    # ...with longer looks (a far bottle detected on few frames)
    # debouncing: a weak positive gets more time before it's passed over, never dropped on one look
    look_stretch: float = 2.5                    # s: a look goes on while new hits keep coming (each gives
                                                 # look_dwell more), up to this long
    check_time: float = 3.0                      # s: before giving up (or the second sweep), a still look
    check_max: float = 5.0                       # centred on every spot with any hits, stretched up to this
    check_spots: int = 3                         # while hits keep coming; the best this many spots
    z_slack: float = 0.05                        # m: the height band is this much wider (depth noise)
    agree_dist: float = 0.12                     # m: head measurements this close together are the same spot
    found_hits: int = 6                          # this many agreeing: the bottle (stop scanning)
    min_hits: int = 3                            # after a whole sweep, the best spot needs at least this many
    fix_time: float = 1.0                        # s looking straight at it (also maps the table under it)
    # marker confirmation (when the head also reads the bottle's ArUco markers: robot.marker_cameras())
    confirm_range: float = 1.2                   # m: within this the head can read the markers (1.8 cm ones:
                                                 # ~17 px at 1 m, too few pixels much past 1.2 m)
    confirm_time: float = 2.0                    # s: a centred look for markers on a spot that has none yet
    marker_hits: int = 2                         # marker sightings near a spot: it's the bottle
    # PARK
    reach_arm: float = 0.30                      # m: arm extension we park for (0.155..0.48)...
    park_arms: tuple = (0.30, 0.34, 0.26, 0.38)  # ...or these, in order, if that pose isn't clear
    reach_band: tuple = (0.22, 0.38)             # m: handoff: no base move if the grasp arm falls in here
    edge_clearance: float = 0.06                 # m: the parked base this far from the table's edge at least
    lidar_margin: float = 0.05                   # m around the base that must be free of lidar points
    turn_speed: float = 1.0                      # rad/s (Hello Robot's own default is about this)
    drive_speed: float = 0.30                    # m/s (the lidar checks the way first)
    parks: int = 4                               # re-parks allowed in all (a reach that ends up off the line)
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
    gripper_extra_wait: float = 2.0              # s more at the pre-grasp while the gripper camera is sending
                                                 # images but hasn't found the bottle yet (a slow detector)
    gripper_stale: float = 1.0                   # s: a gripper camera with no image for longer is "not sending"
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
        self.track = True          # keep the head aimed at the bottle while waiting (off while scanning)
        self.lock = None           # odom (x, y, z): THE bottle's spot (it doesn't move), the head aims here
        self.spot_by = ""          # what last set it: "head" | "gripper"
        self.edge = None           # table: unit (x, y) normal of the table's edge, out toward the robot...
        self.edge_depth = None     # ...and how far in from it the bottle stands (m)
        # the reach works from the spot (ref, odom) and the gripper camera: once the gripper is up near
        # the bottle it hides part of it from the head
        self.ref = None            # odom (x, y, z)
        self.ref_view = None       # a BottleView at the spot (its covariance etc.)
        self.ref_remembered = False   # no camera saw it since the base last moved (grasps at the fixed spot)
        self.gripper_saw = False   # the gripper camera saw it during this reach
        self.holding = False       # the bottle is in the gripper (travel pose goes higher, stays open)
        self.grip_empty_effort = None   # gripper effort closed on nothing, this run (grasp check)
        self.marker_pts = []       # odom: marker sightings (either camera) during the scan

    def phase(self, name, note=""):
        self.res.phase = name
        self.res.log.append((name, note))

    def note(self, name, note=""):
        self.res.log.append((name, note))

    def aim(self):
        """Point the head at THE spot (ctx.lock, odom), held there through turns and drives. The
        spot only changes on purpose (fix / refresh / the gripper camera), never because the
        tracker drifted or latched onto something else for a moment."""
        r = self.robot
        v = r.bottle()
        if self.lock is not None:
            r.look_at(_base3(r, self.lock))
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

HEAD_PAN = (-4.04, 1.73)      # rad: the head's range. It can't wrap around (its cables)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _agreeing(pts, dist):
    """The most measurements within `dist` of their median (0 if none)."""
    if not len(pts):
        return 0
    a = np.asarray(pts, float)
    med = np.median(a, axis=0)
    return int((np.linalg.norm(a - med, axis=1) < dist).sum())


def _base3(r, p):
    """An odom (x, y, z) point in the current base frame."""
    x, y, yaw = r.base_pose()
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c * (p[0] - x) + s * (p[1] - y), -s * (p[0] - x) + c * (p[1] - y), p[2]])


def _reach_view(ctx, gen):
    """What the reach acts on. The gripper camera's own measurements when it has fresh ones (it
    has the clear, close view); else the reference taken before the arm moved, where the base is
    now. Head-only updates during the reach are ignored: the gripper hides part of the bottle from
    the head (robot 3061: the estimate slid 11 cm as the lift came down, and a good reach was
    refused as '8 cm off the arm's line'). A new tracker generation is the same bottle if it's
    within agree_dist of the reference. A gripper-camera view also moves THE spot (ctx.lock): it's
    the most precise, and a miss may have nudged the bottle."""
    r, c = ctx.robot, ctx.cfg
    v = r.bottle()
    tmpl = v if v is not None else ctx.ref_view
    if tmpl is None:
        return None
    ref = _base3(r, ctx.ref) if ctx.ref is not None else None
    g = r.camera_points("gripper", r.now() - 0.6)
    if len(g) >= 2:
        ctx.gripper_saw = True
        pos = np.median(np.asarray(g, float), axis=0)
        ctx.lock, ctx.spot_by = _odom3p(r, pos), "gripper"
        return dataclasses.replace(tmpl, position=pos, age=0.0, generation=gen)
    if v is not None and v.seen_by("gripper", 0.6):
        ctx.gripper_saw = True
        if ref is None or np.linalg.norm(np.asarray(v.position) - ref) < 2 * c.agree_dist:
            ctx.lock, ctx.spot_by = _odom3(r, v), "gripper"
            return dataclasses.replace(v, generation=gen)
        return v                                  # far from the reference: _check calls it moved
    if ref is not None:
        return dataclasses.replace(tmpl, position=ref, age=0.0, generation=gen)
    return v


def _odom3(r, v):
    return _odom3p(r, v.position)


def _odom3p(r, p):
    """A base-frame (x, y, z) point in odom."""
    x, y = to_odom(r.base_pose(), p)
    return np.array([x, y, p[2]])


def on_robot(p):
    """Is a base-frame point inside the robot's own footprint (+5 cm, any height)? The bottle
    can't be there (holding it, it's in the gripper, outside)."""
    from water_bottle_robot.perception.occupancy import FOOTPRINT
    x0, x1, y0, y1 = FOOTPRINT
    return x0 - 0.05 <= p[0] <= x1 + 0.05 and y0 - 0.05 <= p[1] <= y1 + 0.05


def localize(ctx: Ctx, sigma=None, timeout=None, need=None):
    """Look at the bottle until its estimate is within `sigma` (m, horizontal).
    need: a camera that must have seen it recently. Returns the BottleView or None."""
    r = ctx.robot
    sigma = 0.05 if sigma is None else sigma
    timeout = 6.0 if timeout is None else timeout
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


# ------------------------------------------------------------------ SCAN / FIX
# One bottle, not moving, in front of the robot: no debouncing of first sightings, no rejected
# spots. Every head measurement at a plausible height goes into one pile; the densest spot wins.

def _z_band(c):
    """Heights (m above the floor) the bottle's middle can be at."""
    if c.scenario == "handoff":
        return c.hand_z
    return c.table_top[0] + 0.02, c.table_top[1] + c.bottle_height


def on_arm(r, kin, p):
    """Is a base-frame point on the robot's own arm or gripper, wherever the arm is now (any height)?
    The straight gripper sticks out on the arm side in the travel pose, right in the head's view
    when it looks that way: on robot 3061 the head's detector reported it as the bottle (at the
    grasp point, 1.05 m up). The bottle can't be there while the gripper is empty."""
    tip = kin.gy0 - r.joint("arm") - 0.12               # past the fingertips
    return abs(p[0] - kin.gx) <= 0.12 and tip <= p[1] <= -0.10


def _plausible(c, p, r=None):
    """A base-frame head measurement where the bottle could be: at table (or hand) height, not
    too far, not on the robot itself or its arm (the floor, the robot, its gripper and the walls
    were the false sightings on robot 3061)."""
    lo, hi = _z_band(c)
    return lo - c.z_slack <= p[2] <= hi + c.z_slack and math.hypot(p[0], p[1]) <= c.scan_range \
        and not on_robot(p) and (r is None or not on_arm(r, c.kin, p))


def _collect(ctx, since, into, markers=None):
    """Add both cameras' own plausible measurements since `since` (now()) to `into`, in odom. The
    base holds still while they're taken (camera_points are in the current base frame). The
    gripper camera counts too: in the travel pose it looks out to the arm's side (robot 3061 saw
    the bottle with it during the sweep), and after parking it sees the bottle the stowed gripper
    hides from the head. Its own detections are never the gripper itself (no on_arm check)."""
    r, c = ctx.robot, ctx.cfg
    sure = r.marker_cameras()
    for cam in ("head", "gripper", "head_markers"):
        for p in r.camera_points(cam, since):
            p = np.asarray(p, float)
            if _plausible(c, p, r if cam == "head" else None):
                o = _odom3p(r, p)
                into.append(o)
                if markers is not None and cam in sure:
                    markers.append(o)


def _densest(pts, dist):
    """(spot, n): the median of the largest group of points within `dist` of one of them."""
    if not len(pts):
        return None, 0
    a = np.asarray(pts, float)
    near = np.linalg.norm(a[:, None, :] - a[None, :, :], axis=2) < dist
    k = int(near.sum(1).argmax())
    return np.median(a[near[k]], axis=0), int(near[k].sum())


def _spots(pts, dist, k):
    """Up to k (spot, n) groups, most measurements first, each at least 2 * dist from the others."""
    out, rest = [], list(pts)
    while rest and len(out) < k:
        spot, n = _densest(rest, dist)
        out.append((spot, n))
        rest = [p for p in rest if np.linalg.norm(p - spot) >= 2 * dist]
    return out


def _head_still(ctx, timeout=8.0):
    """Wait for the HEAD alone to stop (pan and tilt), not for every joint: the scan runs while the
    arm and lift fold into the travel pose."""
    r = ctx.robot
    r.send()
    prev, still, t = (r.joint("head_pan"), r.joint("head_tilt")), 0, 0.0
    while (still < 3 or t < 0.2) and t < timeout:
        yield
        t += r.dt
        cur = (r.joint("head_pan"), r.joint("head_tilt"))
        still = still + 1 if max(abs(cur[0] - prev[0]), abs(cur[1] - prev[1])) < 0.004 else 0
        prev = cur


def _together(*gens):
    """Run generators side by side, one tick each per tick, until all are done. Returns their values."""
    gens, out = list(gens), [None] * len(gens)
    live = set(range(len(gens)))
    while live:
        for i in sorted(live):
            try:
                next(gens[i])
            except StopIteration as e:
                out[i] = e.value
                live.discard(i)
        if live:
            yield
    return out


def _look(ctx, since, pts, base, stretch, enough=None):
    """Keep looking (the head still) while new hits keep coming: each one gives `base` s more, up to
    `stretch` s in all. Debounce: a bottle the detector only catches on some frames (far, or side-on)
    gets the time it needs instead of being left after one short look. Stops as soon as one spot
    has `enough` hits. Adds what it saw to pts; returns (this look's own points, seconds looked)."""
    t, deadline, seen = 0.0, base, 0
    while t < deadline - 1e-9:
        yield from ctx.pause(0.2)
        t += 0.2
        new = []
        _collect(ctx, since, new)
        if enough is not None and _densest(new, ctx.cfg.agree_dist)[1] >= enough:
            break                                # plenty: no need to look longer
        if len(new) > seen:
            seen = len(new)
            deadline = min(max(deadline, t + base), stretch)
    new = []
    _collect(ctx, since, new, ctx.marker_pts)
    pts.extend(new)
    return new, t


def _markers_near(ctx, spot):
    return sum(1 for p in ctx.marker_pts if np.linalg.norm(p - spot) < 2 * ctx.cfg.agree_dist)


def _confirm(ctx, spot, pts):
    """Is this spot the bottle by its markers? 'markers' (seen on it), 'far' (too far for the head
    to read them: the gripper camera checks it up close), 'n/a' (the head doesn't read markers), or
    'none' (close enough, a centred look, and still no marker on it: likely something else green,
    e.g. robot 3061's own gripper on 2026-12-08)."""
    r, c = ctx.robot, ctx.cfg
    if not any(cam.startswith("head") for cam in r.marker_cameras()):
        return "n/a"
    if _markers_near(ctx, spot) >= c.marker_hits:
        return "markers"
    if np.hypot(*_base3(r, spot)[:2]) > c.confirm_range:
        return "far"
    r.look_at(_base3(r, spot), c.saccade_speed)
    yield from _head_still(ctx)
    yield from _look(ctx, r.now(), pts, c.confirm_time, c.confirm_time)
    return "markers" if _markers_near(ctx, spot) >= c.marker_hits else "none"


_CONFIRM_NOTE = {"markers": ": its markers confirm it", "n/a": "",
                 "far": " (too far for the head to read its markers: the gripper camera checks it up close)"}


def _check_spot(ctx, spot, pts):
    """A still look centred on a candidate spot (check_time, stretched while hits keep coming).
    Returns (spot refined, hits near it in this look, seconds looked)."""
    r, c = ctx.robot, ctx.cfg
    r.look_at(_base3(r, spot), c.saccade_speed)
    yield from _head_still(ctx)
    new, t = yield from _look(ctx, r.now(), pts, c.check_time, c.check_max)
    near = [p for p in new if np.linalg.norm(p - spot) < c.agree_dist]
    return (np.median(np.asarray(near), axis=0) if near else spot), len(near), t


def scan(ctx: Ctx):
    """SCAN: the head sweeps all the way round (no base turns: the head's pan range and view cover
    360 deg). Returns the bottle's spot (odom x, y, z) or None.

    Nothing is ever rejected on one look (debouncing): every plausible head measurement stays in
    the pile, a look goes on while hits keep coming, and before it gives up (or sweeps again)
    every candidate spot gets a centred look. It stops early on a strong look (found_hits in
    one look, at least found_hits per look_dwell: the bottle on about half the frames), and after
    the sweep it takes a spot seen found_hits times with nothing else close (half as many or
    fewer) without looking again.

    Markers: when the head also reads the bottle's ArUco markers (robot.marker_cameras()), a spot
    within confirm_range must show them before it's taken (a centred look if it has none yet).
    A close spot without markers isn't dropped: it's only taken if nothing better turns up. Far
    spots go ahead (the gripper camera reads the markers up close). Otherwise the candidates are
    compared, not judged alone: the one seen on the most frames in its centred look wins (a far
    bottle seen now and then still wins when there's nothing better; something that flickers
    loses to the real bottle)."""
    r, c = ctx.robot, ctx.cfg
    ctx.phase("SCAN", f"one sweep all the way round ({len(c.scan_pans)} views, tilt {c.scan_tilt:.2f})")
    ctx.track = False
    pts, n = [], 0
    ctx.marker_pts = []
    weak = []                                    # close spots with no markers on them: only if nothing else

    def unweak(ps):
        return [p for p in ps if all(np.linalg.norm(p - w) >= 2 * c.agree_dist for w, _ in weak)]

    def no_markers(spot, m):
        weak.append((spot, m))
        ctx.note("UNCONFIRMED", f"spot {np.round(spot, 2).tolist()} (odom), {m} views: no markers on it in a "
                                f"{c.confirm_time:.0f} s look from {np.hypot(*_base3(r, spot)[:2]):.1f} m; "
                                "looking for something better")

    passes = (((c.scan_tilt,), c.scan_pans, c.look_dwell), (c.rescan_tilts, c.rescan_pans, c.rescan_dwell))
    try:
        for k, (tilts, pans, dwell) in enumerate(passes):
            if k:
                ctx.note("RESCAN", f"not sure yet (best spot: {n} views): slower, "
                                   f"{len(tilts)} rows of {len(pans)}")
            for tilt in tilts:
                order = list(pans)              # a snake from the end nearest the head
                if abs(order[-1] - r.joint("head_pan")) < abs(order[0] - r.joint("head_pan")):
                    order.reverse()
                for pan in order:
                    r.move("head_pan", pan, c.saccade_speed)
                    r.move("head_tilt", tilt, c.saccade_speed)
                    yield from _head_still(ctx)
                    t0 = r.now()                 # frames from here on: the head is still
                    new, t = yield from _look(ctx, t0, pts, dwell, max(dwell, c.look_stretch), c.found_hits)
                    spot, m = _densest(unweak(new), c.agree_dist)
                    if m >= c.found_hits and m / t >= c.found_hits / dwell:   # strong: on most frames
                        ok = yield from _confirm(ctx, spot, pts)
                        if ok != "none":
                            ctx.note("FOUND", f"at {np.round(spot, 2).tolist()} (odom): {m} views in one look"
                                              + _CONFIRM_NOTE[ok])
                            return spot
                        no_markers(spot, m)
            cands = _spots(unweak(pts), c.agree_dist, c.check_spots)
            if cands and cands[0][1] >= c.found_hits and (len(cands) == 1 or cands[1][1] * 2 <= cands[0][1]):
                # seen plenty in the sweep and nothing else comes close: no need to look again
                spot, m = cands[0]
                ok = yield from _confirm(ctx, spot, pts)
                if ok != "none":
                    ctx.note("FOUND", f"at {np.round(spot, 2).tolist()} (odom): {m} views in the sweep"
                                      + (f", the next spot only {cands[1][1]}" if len(cands) > 1 else "")
                                      + _CONFIRM_NOTE[ok])
                    return spot
                no_markers(spot, m)
                cands = _spots(unweak(pts), c.agree_dist, c.check_spots)
            best = None
            for spot, m in cands:
                spot, n, t = yield from _check_spot(ctx, spot, pts)
                rate = n / max(t, 1e-3)
                ctx.note("CHECK", f"spot {np.round(spot, 2).tolist()} (odom): {m} views in the sweep, "
                                  f"{n} in a {t:.1f} s centred look")
                if n < c.min_hits or (best is not None and rate <= best[1]):
                    continue
                ok = yield from _confirm(ctx, spot, pts)
                if ok == "none":
                    no_markers(spot, n)
                    continue
                best = (spot, rate, n, ok)
            if best is not None:
                ctx.note("FOUND", f"at {np.round(best[0], 2).tolist()} (odom): {best[2]} views in a centred look"
                                  f" ({best[1]:.1f}/s, the best of the candidates)" + _CONFIRM_NOTE[best[3]])
                return best[0]
            n = max([m for _, m in _spots(unweak(pts), c.agree_dist, 1)] or [0])
        if weak:
            # never drop a real bottle whose markers the head just couldn't read: the best of them
            spot, m = max(weak, key=lambda w: w[1])
            ctx.note("FOUND", f"at {np.round(spot, 2).tolist()} (odom): {m} views, NO markers seen on it "
                              "(nothing better anywhere): going on the band alone")
            return spot
        ctx.note("NOT_FOUND", f"{len(pts)} views at a plausible height, the best spot only {n}")
        return None
    finally:
        ctx.track = True


def fix(ctx: Ctx, spot, seconds=None, tag="FIX"):
    """Look straight at the spot and take the median of the head's views near it: THE bottle's
    spot from here on (ctx.lock). Keeps the old spot if the head can't see it now (the stowed
    gripper is in its way next to the table) or if the gripper camera set it (more precise
    than the head up close). Returns the number of views."""
    r, c = ctx.robot, ctx.cfg
    ctx.lock = np.asarray(spot, float)
    yield from ctx.settle(6.0)
    ctx.aim()
    yield from ctx.settle(6.0)
    t0 = r.now()
    yield from ctx.pause(c.fix_time if seconds is None else seconds)
    pts = []
    _collect(ctx, t0, pts)
    near = [p for p in pts if np.linalg.norm(p - ctx.lock) < 2 * c.agree_dist]
    if len(near) < c.min_hits:
        ctx.note(tag, f"{len(near)} head views of it from here: keeping the spot "
                      f"{np.round(ctx.lock, 3).tolist()} (odom)")
        return len(near)
    new = np.median(np.asarray(near), axis=0)
    if ctx.spot_by == "gripper":
        ctx.note(tag, f"{len(near)} head views, {np.linalg.norm(new - ctx.lock) * 100:.1f} cm from the gripper "
                      "camera's spot: keeping that one")
        return len(near)
    ctx.note(tag, f"at {np.round(new, 3).tolist()} (odom), {len(near)} head views "
                  f"({np.linalg.norm(new - ctx.lock) * 100:.1f} cm from before)")
    ctx.lock, ctx.spot_by = new, "head"
    return len(near)


def _spot_view(ctx):
    """THE spot as a BottleView in the current base frame (what the reach plans from)."""
    r = ctx.robot
    v = r.bottle()
    sig = 0.01 if ctx.spot_by == "gripper" else 0.02
    return BottleView(_base3(r, ctx.lock), np.eye(3) * sig ** 2, 0.0, dict(v.sources) if v else {},
                      max(10, v.n if v else 0), v.generation if v else 0)


# ------------------------------------------------------------------ the table's edge

def table_edge(grid, spot, robot_xy, max_in=0.35):
    """The table's edge in front of the bottle, from the head's obstacle map: (normal, depth) with
    normal the edge's unit (x, y) normal pointing out toward the robot and depth how far in from
    the edge the bottle stands (m); (None, None) if the map doesn't show a clear straight edge
    facing the robot. Marches across the map from the robot's side toward the bottle, in lines
    side by side; the first occupied cell of each line is on the edge; a line fit (RANSAC) takes
    out the odd chair or bag."""
    occ = grid.occupied()
    b = np.asarray(spot[:2], float)
    u = b - np.asarray(robot_xy, float)
    if np.linalg.norm(u) < 0.3:
        return None, None
    u /= np.linalg.norm(u)                       # robot -> bottle
    w = np.array([-u[1], u[0]])
    edge = []
    for s in np.arange(-0.40, 0.401, grid.res):
        for d in np.arange(-(max_in + 0.25), 0.10, grid.res / 2):
            q = b + u * d + w * s
            i, j = grid.cell(*q)
            if 0 <= i < grid.n and 0 <= j < grid.n and occ[i, j]:
                edge.append(q)
                break
    if len(edge) < 8:
        return None, None
    E = np.asarray(edge)
    rng = np.random.default_rng(0)
    best = None
    for _ in range(80):
        i, j = rng.choice(len(E), 2, replace=False)
        d = E[j] - E[i]
        if np.linalg.norm(d) < 0.12:
            continue
        nrm = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        inl = np.abs((E - E[i]) @ nrm) < 0.03
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 8:
        return None, None
    P = E[best]
    if np.ptp((P - b) @ w) < 0.25:              # too short to trust its direction
        return None, None
    m = P.mean(0)
    d = np.linalg.svd(P - m)[2][0]
    nrm = np.array([-d[1], d[0]])
    if nrm @ -u < 0:
        nrm = -nrm                               # out of the table, toward the robot
    if nrm @ -u < math.cos(math.radians(60)):    # an edge not facing the robot: not the one
        return None, None
    depth = float((m - b) @ nrm)
    if not -0.03 <= depth <= max_in:
        return None, None
    return nrm, depth


# ------------------------------------------------------------------ PARK

def _footprint_corners(pose):
    from water_bottle_robot.perception.occupancy import FOOTPRINT
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    x0, x1, y0, y1 = FOOTPRINT
    return np.array([(x + c * a - s * b_, y + s * a + c * b_) for a in (x0, x1) for b_ in (y0, y1)])


def _lidar_points(ctx):
    """The lidar scan (odom N x 2) without the robot itself (points inside its footprint now,
    + 5 cm: its own mast cables, the run-stop...), or None if there's no scan."""
    from water_bottle_robot.perception.occupancy import FOOTPRINT
    r = ctx.robot
    pts = r.scan_points() if hasattr(r, "scan_points") else None
    if pts is None:
        return None
    pts = np.asarray(pts, float).reshape(-1, 2)
    x, y, yaw = r.base_pose()
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = pts[:, 0] - x, pts[:, 1] - y
    bx, by = c * dx + s * dy, -s * dx + c * dy
    x0, x1, y0, y1 = FOOTPRINT
    inside = (bx >= x0 - 0.05) & (bx <= x1 + 0.05) & (by >= y0 - 0.05) & (by <= y1 + 0.05)
    return pts[~inside]


def park_goal(ctx, arm):
    """The table pose for an arm extension: alongside the edge (the arm's line along the edge's
    normal), the bottle on the arm's line at `arm`. Also how far the base stays out of the table
    (m; None if the edge is unknown)."""
    from water_bottle_robot.perception.occupancy import grasp_pose_for
    r, c, kin, lim = ctx.robot, ctx.cfg, ctx.cfg.kin, ctx.cfg.lim
    b = ctx.lock[:2]
    n = ctx.edge
    if n is None:                                # no edge on the map: take it to face the robot
        x, y, _ = r.base_pose()
        n = np.array([x, y]) - b
        n /= np.linalg.norm(n)
    reach = -(kin.gy0 - arm + lim.grasp_depth)    # base center -> bottle, along the base's -y
    goal = grasp_pose_for(b, math.atan2(n[1], n[0]), reach)
    # the edge: where it was measured, else as close as the assumptions allow (the bottle
    # edge_margin in): the base's corners must all stay out of the table by edge_clearance
    depth = ctx.edge_depth if ctx.edge is not None else c.edge_margin
    edge_pt = b + n * depth
    out = float(((_footprint_corners(goal) - edge_pt) @ n).min())
    return goal, out


DETOURS = tuple(math.radians(a) for a in (-20, 20, -40, 40, -60, 60))   # leave this far off the chord


def park(ctx: Ctx):
    """PARK (table): to the pose alongside the table's edge, with the bottle on the arm's line, on
    one smooth curve (turn-drive-turn on robots that can't drive by velocity), checked clear on
    the lidar. Then a fresh look at the spot. Raises TaskFailed if no pose / way is clear."""
    from water_bottle_robot.manipulation.base_path import PathAborted, curves_to, path_clear_of_points
    from water_bottle_robot.perception.occupancy import FOOTPRINT
    r, c = ctx.robot, ctx.cfg
    ctx.phase("PARK")
    pose = r.base_pose()
    scan_pts = _lidar_points(ctx)
    if scan_pts is None:
        ctx.note("NO_LIDAR", "no lidar scan: parking without checking the way is clear")
    tried = []
    if _parked_already(ctx):
        ctx.note("PARKED", "the bottle is already on the arm's line, within reach")
        yield from _face_arm(ctx)
        n = yield from fix(ctx, ctx.lock, seconds=1.0, tag="LOOK")
        ctx.ref_remembered = n < c.min_hits and ctx.spot_by != "gripper"
        return
    for arm in [c.reach_arm] + [a for a in c.park_arms if a != c.reach_arm]:
        goal, out = park_goal(ctx, arm)
        if out < c.edge_clearance:
            tried.append(f"arm {arm:.2f}: base {out * 100:.0f} cm from the table's edge")
            continue
        if math.hypot(goal[0] - pose[0], goal[1] - pose[1]) < 0.015 and abs(_wrap(goal[2] - pose[2])) < math.radians(1.5):
            ctx.note("PARKED", "already there")
            break
        path = None
        for detours in ((), DETOURS):          # the direct curves first; then ones that bow around
            cands = sorted(curves_to(pose, goal, detours=detours), key=lambda kp: _drive_time(kp[1], c))
            if not r.drives_velocity:            # turn-drive-turn only: the straight candidates
                cands = [(k, p) for k, p in cands if p.turning < 1e-3 and not p.reverse]
            path = next((p for _, p in cands
                         if path_clear_of_points(scan_pts, p, pose[2], FOOTPRINT, c.lidar_margin)), None)
            if path is not None:
                break
        if path is None:
            tried.append(f"arm {arm:.2f}: the lidar sees something in the way")
            continue
        ctx.note("PATH", f"arm {arm:.2f}: {path.describe()}"
                         + ("" if ctx.edge is None else f" (base {out * 100:.0f} cm out from the edge)"))
        yield from stow_for_driving(ctx)
        if r.drives_velocity:
            from water_bottle_robot.manipulation.base_path import follow_path
            try:
                err, err_yaw = yield from ctx.wait(follow_path(r, path, c.drive_speed, c.turn_speed))
            except PathAborted as e:
                raise TaskFailed(f"stopped on the way to the table: {e}")
            ctx.note("ARRIVED", f"{err * 100:.1f} cm, {math.degrees(err_yaw):.1f} deg from the pose")
        else:
            yield from drive_route(ctx, [], goal)
        break
    else:
        raise TaskFailed("no clear place beside the table to grasp from (" + "; ".join(tried) + ")")
    yield from _face_arm(ctx)
    n = yield from fix(ctx, ctx.lock, seconds=1.0, tag="LOOK")
    ctx.ref_remembered = n < c.min_hits and ctx.spot_by != "gripper"


def _drive_time(path, c):
    """Rough seconds to follow a path: driving (turning along the curve as it goes, at most
    turn_speed), the turns in place at either end, and ~1 s settling."""
    return (max(path.length / c.drive_speed, path.turning / c.turn_speed)
            + (abs(path.turn0) + abs(path.turn1)) / c.turn_speed + (1.0 if path.length > 0 else 0.0))


def _parked_already(ctx):
    """Is the base already where it would park: the spot within 3 cm of the arm's line at an arm
    extension in reach_band, the base along the edge (within 10 deg, if the edge is known) and
    out of the table?"""
    r, c, kin, lim = ctx.robot, ctx.cfg, ctx.cfg.kin, ctx.cfg.lim
    p = _base3(r, ctx.lock)
    arm = grasp_arm_for(kin, lim, p)
    if abs(p[0] - kin.gx) > 0.03 or not c.reach_band[0] <= arm <= c.reach_band[1]:
        return False
    if ctx.edge is None:
        return True
    pose = r.base_pose()
    along = math.atan2(-ctx.edge[0], ctx.edge[1])           # the parked yaw (grasp_pose_for)
    if abs(_wrap(pose[2] - along)) > math.radians(10):
        return False
    edge_pt = ctx.lock[:2] + ctx.edge * ctx.edge_depth
    return float(((_footprint_corners(pose) - edge_pt) @ ctx.edge).min()) >= c.edge_clearance


def _face_arm(ctx):
    """Turn in place (a little) to put the spot on the arm's line."""
    r, c, kin = ctx.robot, ctx.cfg, ctx.cfg.kin
    turn = plan_turn(_base3(r, ctx.lock)[:2], kin)
    if turn is None:
        raise TaskFailed("the bottle is on top of the robot?")
    if abs(turn) > math.radians(1.0):
        ctx.note("TURN", f"{math.degrees(turn):+.1f} deg to put it on the arm's line")
        if abs(turn) > math.radians(10):
            yield from stow_for_driving(ctx)
        r.turn_base(turn, c.turn_speed)
        yield from ctx.settle()


def park_simple(ctx: Ctx):
    """PARK (handoff): a person holds it out in front: face it, drive to the preferred reach,
    turn to put it on the arm's line."""
    r, c, kin, lim = ctx.robot, ctx.cfg, ctx.cfg.kin, ctx.cfg.lim
    ctx.phase("PARK")
    p = _base3(r, ctx.lock)
    rho_for = lambda a: math.hypot(kin.gx, kin.gy0 - a + lim.grasp_depth)   # noqa: E731
    rho = math.hypot(p[0], p[1])
    if not rho_for(c.reach_band[0]) <= rho <= rho_for(c.reach_band[1]):
        face = math.atan2(p[1], p[0])
        drive = rho - rho_for(c.reach_arm)
        ctx.note("DRIVE", f"bottle {rho:.2f} m away: face it ({math.degrees(face):+.0f} deg), drive {drive:+.2f} m")
        yield from stow_for_driving(ctx)
        r.turn_base(face, c.turn_speed)
        yield from ctx.settle()
        r.translate_base(drive, c.drive_speed)
        yield from ctx.settle(30.0)
    yield from _face_arm(ctx)
    n = yield from fix(ctx, ctx.lock, seconds=1.0, tag="LOOK")
    ctx.ref_remembered = n < c.min_hits and ctx.spot_by != "gripper"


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
    if look > r.joint("arm") + 0.02:
        ctx.note("GRIPPER_LOOK", f"arm out to {look:.2f} m for the gripper camera's view")
        r.move("arm", look, lim.arm_speed)
        yield from ctx.settle()
    else:                                         # a short reach: it already looks from here
        ctx.note("GRIPPER_LOOK", f"from here (arm {r.joint('arm'):.2f} m): the grasp is only {planned:.2f} m out")
    t = 0.0
    while t < c.final_wait and not ctx.gripper_saw:
        _reach_view(ctx, gen)
        yield
        t += r.dt
    if not ctx.gripper_saw:
        ctx.note("GRIPPER_LOOK", "the gripper camera doesn't see it from there: going on the earlier estimate")


def _gripper_cam_live(ctx):
    """Is the gripper camera sending images? (True if the robot can't tell.)"""
    age = ctx.robot.camera_frame_age("gripper")
    return age is None or age <= ctx.cfg.gripper_stale


def _gripper_cam_status(ctx):
    age = ctx.robot.camera_frame_age("gripper")
    if age is None:
        return "the gripper camera didn't see it"
    if age <= ctx.cfg.gripper_stale:
        return f"the gripper camera is sending images (last {age:.1f} s ago) but didn't see it"
    if math.isinf(age):
        return "the gripper camera has sent NO images this run (check its driver / USB)"
    return f"the gripper camera has sent no image for {age:.0f} s (stalled? check its driver / USB)"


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
    if v is None and not ctx.gripper_saw and _gripper_cam_live(ctx):
        # it's sending images but hasn't found it yet: a little longer (the detector may be slow)
        v = yield from localize(ctx, sigma=c.final_sigma, timeout=c.gripper_extra_wait, need="gripper")
        _reach_view(ctx, gen)
    if v is None and not ctx.gripper_saw:
        # The head fixed the spot (in odom) before the drive and the base parked on it: grasp there.
        # Re-parking doesn't help (robot 3061, 2026-12-08: four identical re-parks, the bottle on the
        # arm's line each time, never grasped); the grasp check after the lift catches a miss.
        where = "the head's fixed spot" if ctx.ref_remembered else "the estimate from before the reach"
        ctx.note("FINAL_BLIND", f"{_gripper_cam_status(ctx)}: grasping at {where}")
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
    # the head looks at the bottle and holds still for the whole check
    ctx.track = False
    try:
        if ctx.lock is not None:
            r.look_at(_base3(r, ctx.lock) + np.array([0.0, 0.0, c.verify_lift / 2]))
        r.gripper_empty(False)                    # the head checks the bottle IN the gripper now
        r.set_gripper("closed")
        yield from ctx.wait(r.wait_gripper())
        yield from ctx.pause(0.3)
        eff = yield from _gripper_effort(ctx)
        if senses and not r.gripper_holding():
            return False, "gripper closed on nothing"
        if c.scenario == "handoff":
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
    r.gripper_empty(True)
    yield from ctx.wait(r.wait_gripper())
    r.move("arm", max(0.0, r.joint("arm") - 0.12), lim.arm_approach_speed)
    yield from ctx.settle()


def pickup(robot, cfg: PickupConfig = PickupConfig(), res: Result = None):
    """The whole task: SCAN -> FIX -> (PARK -> REACH -> GRASP) until held -> lift and pull in."""
    res = res if res is not None else Result()
    ctx = Ctx(robot, cfg, res)
    lim = cfg.lim
    ctx.phase("START")
    # a bottle the localizer remembers from an earlier run doesn't count: it must be seen now
    # (on the robot a stale false sighting made a full run skip the search altogether)
    robot.forget_bottle()
    robot.gripper_empty(True)

    def travel_pose():
        yield from stow_for_driving(ctx)
        if ctx.grip_empty_effort is None and robot.joint("arm") < 0.05:
            yield from close_empty(ctx)       # already stowed: still measure the empty close once

    # the arm and lift fold into the travel pose WHILE the head scans (the scan only needs the head)
    _, spot = yield from _together(travel_pose(), scan(ctx))
    if spot is None:
        where = "held out near the robot" if cfg.scenario == "handoff" else \
            f"on a table ({cfg.table_top[0]:.2f}-{cfg.table_top[1]:.2f} m high) within {cfg.scan_range:.1f} m"
        res.ok, res.reason = False, f"didn't find the bottle {where}"
        return res
    ctx.phase("FIX")
    if cfg.scenario == "table":
        robot.clear_obstacle_map()            # map the table fresh while looking at the bottle
    yield from fix(ctx, spot)
    if cfg.scenario == "table":
        grid = robot.obstacle_map()
        if grid is not None:
            ctx.edge, ctx.edge_depth = table_edge(grid, ctx.lock, robot.base_pose()[:2], cfg.edge_margin + 0.15)
        if ctx.edge is not None:
            ctx.note("EDGE", f"the table's edge {ctx.edge_depth * 100:.0f} cm in front of the bottle, facing "
                             f"{math.degrees(math.atan2(ctx.edge[1], ctx.edge[0])):.0f} deg (odom)")
        else:
            ctx.note("EDGE", "no clear table edge on the map: taking it to face the robot")
    if cfg.stop_after == "search":
        v = _spot_view(ctx)
        ctx.note("BOTTLE", f"at {np.round(v.position, 3).tolist()} (base frame)")
        res.ok, res.reason = True, "stopped after search"
        return res
    grasps = parks = 0
    while True:
        try:
            if parks >= cfg.parks:
                raise TaskFailed(f"couldn't line up with the bottle ({parks} tries at parking)")
            parks += 1
            yield from (park(ctx) if cfg.scenario == "table" else park_simple(ctx))
            if cfg.stop_after == "place":
                res.ok, res.reason = True, "stopped after placing the base"
                return res
            # the reach's reference: THE spot, with the arm still in
            v = _spot_view(ctx)
            ctx.ref, ctx.ref_view, ctx.gripper_saw = ctx.lock.copy(), v, False
            yield from prepare_arm(ctx, grasp_height(ctx, v) - cfg.kin.gz0)
            arm = yield from reach(ctx, v)
            if cfg.stop_after == "reach":
                ctx.phase("STOPPED", "at the grasp point, gripper open; pulling back without grasping")
                yield from back_off(ctx)
                yield from stow_for_driving(ctx)
                res.ok, res.reason = True, "stopped after the reach"
                return res
            grasps += 1
            ok, why = yield from grasp_and_verify(ctx, arm)
            if ok:
                break
            ctx.note("MISS", f"attempt {grasps}: {why}")
            yield from back_off(ctx)
            if grasps >= cfg.attempts:
                raise TaskFailed(f"no grasp after {grasps} attempts")
        except TaskFailed as e:
            ctx.note("FAIL", str(e))
            robot.set_gripper("open")
            robot.move("arm", 0.0, lim.arm_speed)
            yield from ctx.settle()
            res.ok, res.reason = False, str(e)
            return res
        except BottleLost as e:
            # the bottle hasn't moved: only the line-up was off. Arm in, park again from the
            # (refined) spot
            ctx.note("REPARK", f"{e}")
            robot.move("arm", 0.0, lim.arm_speed)
            yield from ctx.settle()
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
