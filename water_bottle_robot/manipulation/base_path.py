"""
Smooth base placement: ONE curve from where the base is to the grasp pose (the bottle on
the arm's line, the arm pointing at it), followed closed-loop on odom with base velocities.

The grasp pose's heading runs along the table edge (the arm points sideways), so the curve
leaves along the robot's heading and arrives along the edge: the base arcs in alongside the
table instead of turn, drive straight, turn.

    path = plan_smooth_path(grid, bottle_xy, robot_pose, reaches=[0.665, 0.705])   # Path or None
    err = yield from follow_path(robot, path, v_max=0.12, w_max=0.4)              # (m, rad) off at the end

Curves are cubic Hermite splines: end points the start and goal positions, end tangents the
start and goal headings (driving forward, or in reverse along both). An optional turn in
place first points the base along the chord when its own heading is a bad start. Each
candidate must stay above a minimum turning radius, and the base footprint, sampled along
it, must be clear on the obstacle map. The cheapest clear one wins (length + turning).

Pure numpy, no ROS. Units: m, rad, the odom frame.
"""
import math
from dataclasses import dataclass

import numpy as np

from water_bottle_robot.perception.occupancy import grasp_pose_for


class PathAborted(Exception):
    pass


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class Path:
    pts: np.ndarray            # N x 2, every ~2 cm
    heading: np.ndarray        # N, base yaw at each point (path tangent, + pi when reversing)
    cum: np.ndarray            # N, arc length from the start
    reverse: bool
    turn0: float               # rad: turn in place before driving (signed)
    goal: tuple                # (x, y, yaw)
    max_curv: float
    turning: float             # rad: total heading change along the curve
    turn1: float = 0.0         # rad: turn in place at the end (to the goal yaw), signed

    @property
    def length(self):
        return float(self.cum[-1])

    def describe(self):
        how = "reversing" if self.reverse else "forward"
        first = f", turning {math.degrees(self.turn0):+.0f} deg first" if abs(self.turn0) > math.radians(1) else ""
        last = f", then {math.degrees(self.turn1):+.0f} deg in place" if abs(self.turn1) > math.radians(1) else ""
        return (f"curve {self.length:.2f} m {how}{first}{last}, to ({self.goal[0]:.2f}, {self.goal[1]:.2f}) "
                f"heading {math.degrees(self.goal[2]):.0f} deg")

    @property
    def end_yaw(self):
        """The base's yaw where the curve ends (before turn1)."""
        return float(self.heading[-1])


def hermite(start, goal, scale=1.0, reverse=False, turn0=0.0, end_yaw=None, step=0.02):
    """Path from start=(x, y, yaw) (after turning turn0 in place) to goal=(x, y, yaw), arriving
    with the base at end_yaw (default: the goal's) and then turning in place to the goal's."""
    p0, p1 = np.array(start[:2], float), np.array(goal[:2], float)
    yaw0 = start[2] + turn0
    yaw1 = goal[2] if end_yaw is None else end_yaw
    d = float(np.hypot(*(p1 - p0)))
    if d < 0.03:                                   # already there: just turn
        return Path(p0[None], np.array([float(start[2])]), np.zeros(1), False, 0.0, tuple(goal), 0.0, 0.0,
                    _wrap(goal[2] - start[2]))
    sgn = -1.0 if reverse else 1.0
    t0 = sgn * scale * d * np.array([math.cos(yaw0), math.sin(yaw0)])
    t1 = sgn * scale * d * np.array([math.cos(yaw1), math.sin(yaw1)])     # yaw1: the BASE's yaw (reversing too)
    n = max(12, int(2.0 * d / step))
    s = np.linspace(0.0, 1.0, n)[:, None]
    P = (2 * s**3 - 3 * s**2 + 1) * p0 + (s**3 - 2 * s**2 + s) * t0 + (-2 * s**3 + 3 * s**2) * p1 + (s**3 - s**2) * t1
    dP = (6 * s**2 - 6 * s) * p0 + (3 * s**2 - 4 * s + 1) * t0 + (6 * s - 6 * s**2) * p1 + (3 * s**2 - 2 * s) * t1
    ddP = (12 * s - 6) * p0 + (6 * s - 4) * t0 + (6 - 12 * s) * p1 + (6 * s - 2) * t1
    speed = np.maximum(np.hypot(dP[:, 0], dP[:, 1]), 1e-9)
    curv = np.abs(dP[:, 0] * ddP[:, 1] - dP[:, 1] * ddP[:, 0]) / speed**3
    tangent = np.arctan2(dP[:, 1], dP[:, 0])
    heading = tangent + (math.pi if reverse else 0.0)
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    turning = float(np.sum(np.abs(_wrap(np.diff(tangent)))))
    return Path(P, heading, cum, reverse, turn0, tuple(goal), float(curv.max()), turning,
                _wrap(goal[2] - heading[-1]))


def path_clear(grid, path, start_yaw, margin=0.04, occ=None):
    """The footprint clear along the whole path (and through the turn in place at its start)."""
    occ = grid.occupied() if occ is None else occ
    x0, y0 = (float(v) for v in path.pts[0])
    if abs(path.turn0) > math.radians(1):
        if not grid.free_rotation(x0, y0, start_yaw, start_yaw + path.turn0, margin=margin, occ=occ):
            return False
    every = max(1, int(round(0.04 / (path.length / (len(path.pts) - 1))))) if path.length > 0 else 1
    for i in range(1, len(path.pts), every):      # (every ~4 cm) the start pose is where the base already is
        if not grid.free_footprint(float(path.pts[i, 0]), float(path.pts[i, 1]), float(path.heading[i]),
                                   margin=margin, occ=occ):
            return False
    gx, gy, gyaw = path.goal
    if abs(path.turn1) > math.radians(1):
        return grid.free_rotation(gx, gy, path.end_yaw, gyaw, margin=margin, occ=occ)
    return grid.free_footprint(gx, gy, gyaw, margin=margin, occ=occ)


def curves_to(robot_pose, goal, scales=(0.6, 0.9, 1.3), min_radius=0.30, turn_cost=0.15, spin_cost=0.4,
              detours=()):
    """Candidate curves from robot_pose to one goal pose, cheapest first, as (cost, Path).
    Forward or reversing; leaving along the base's heading, after turning to the chord, or (detours,
    rad) after turning that far off the chord, so the curve bows around something on the way;
    arriving at the goal's yaw or along the chord (then turning in place: with both turns
    that's turn-drive-turn, for short sideways shifts no curve this tight can make). Turning
    costs `turn_cost` per rad along the curve, `spin_cost` per rad in place."""
    rx, ry, ryaw = robot_pose
    chord = math.atan2(goal[1] - ry, goal[0] - rx)
    cands = []
    for rev in (False, True):
        along = _wrap(chord + (math.pi if rev else 0.0))       # base yaw driving along the chord
        for turn0 in {0.0, round(_wrap(along - ryaw), 6)} | {round(_wrap(along + d - ryaw), 6) for d in detours}:
            for end in {round(goal[2], 6), round(along, 6)}:
                for sc in scales:
                    p = hermite(robot_pose, goal, sc, rev, turn0, end)
                    if p.max_curv > 1.0 / min_radius:
                        continue
                    cost = p.length + turn_cost * p.turning + spin_cost * (abs(p.turn0) + abs(p.turn1))
                    cands.append((cost, len(cands), p))
                    if p.length == 0.0:
                        return [(cost, p)]
    return [(c, p) for c, _, p in sorted(cands, key=lambda c: (c[0], c[1]))]


def plan_smooth_path(grid, bottle_xy, robot_pose, reaches, step_deg=15, scales=(0.6, 0.9, 1.3),
                     min_radius=0.30, reach_cost=1.0, turn_cost=0.15, spin_cost=0.4):
    """The cheapest clear curve to any grasp pose around the bottle, or None. `reaches`: base
    center -> bottle distances (m), preferred first; each extra meter costs `reach_cost`.
    grid=None plans without obstacles (only the curvature limit)."""
    reaches = [reaches] if np.isscalar(reaches) else list(reaches)
    occ = None if grid is None else grid.occupied()
    cands = []
    for rc in reaches:
        for k in range(int(360 / step_deg)):
            goal = grasp_pose_for(bottle_xy, math.radians(k * step_deg), rc)
            if occ is not None and not grid.free_footprint(*goal, occ=occ):
                continue
            for cost, p in curves_to(robot_pose, goal, scales, min_radius, turn_cost, spin_cost):
                cands.append((cost + reach_cost * abs(rc - reaches[0]), len(cands), p))
    for cost, _, p in sorted(cands, key=lambda c: (c[0], c[1])):
        if occ is None or path_clear(grid, p, robot_pose[2], occ=occ):
            return p
    return None


def _box_has(pts, box, x, y, yaw, margin):
    """Any of the (N x 2) points inside the base-frame box (+ margin) at pose (x, y, yaw)?"""
    if pts is None or not len(pts):
        return False
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = pts[:, 0] - x, pts[:, 1] - y
    bx, by = c * dx + s * dy, -s * dx + c * dy
    x0, x1, y0, y1 = box
    return bool(((bx >= x0 - margin) & (bx <= x1 + margin) & (by >= y0 - margin) & (by <= y1 + margin)).any())


def path_clear_of_points(pts, path, start_yaw, box, margin=0.05, step=math.radians(5)):
    """The base-frame box (the footprint) clear of the obstacle points (odom N x 2, e.g. a lidar
    scan) all along the path: through the turn in place at its start, every ~3 cm of the curve,
    and the turn in place at its end."""
    if pts is None or not len(pts):
        return True
    x0, y0 = (float(v) for v in path.pts[0])
    for k in range(int(abs(path.turn0) / step) + 1):
        if _box_has(pts, box, x0, y0, start_yaw + math.copysign(k * step, path.turn0), margin):
            return False
    every = max(1, int(round(0.03 / (path.length / (len(path.pts) - 1))))) if path.length > 0 else 1
    for i in range(1, len(path.pts), every):
        if _box_has(pts, box, float(path.pts[i, 0]), float(path.pts[i, 1]), float(path.heading[i]), margin):
            return False
    gx, gy, gyaw = path.goal
    y1 = path.end_yaw
    for k in range(int(abs(path.turn1) / step) + 2):
        a = y1 + math.copysign(min(k * step, abs(path.turn1)), path.turn1)
        if _box_has(pts, box, gx, gy, a, margin):
            return False
    return True


def _rotate_to(robot, target, w_max, tol, timeout):
    t = 0.0
    while True:
        e = _wrap(target - robot.base_pose()[2])
        if abs(e) < tol:
            return
        w = math.copysign(min(w_max, max(0.08, 1.5 * abs(e))), e)
        robot.drive_velocity(0.0, w)
        yield
        t += robot.dt
        if t > timeout:
            raise PathAborted(f"the base didn't turn to {math.degrees(target):.0f} deg in {timeout:.0f} s")


def follow_path(robot, path, v_max, w_max, lookahead=0.15, tol_xy=0.01, tol_yaw=math.radians(2.0),
                max_err=0.15):
    """Drive `path` with base velocities: turn in place (turn0), pure pursuit along the curve,
    a straight creep along the base's heading to fix the distance left, then turn in place to
    the goal heading (turn1, and any heading error). Always stops the base (stop_base) on the
    way out. Returns (m, rad) off the goal."""
    gx, gy, gyaw = path.goal
    timeout = 15.0 + (2.0 * path.length / max(1e-3, v_max)
                      + 2.0 * (path.turning + abs(path.turn0) + abs(path.turn1)) / max(1e-3, w_max))
    t = 0.0
    try:
        if len(path.pts) > 1:
            yield from _rotate_to(robot, robot.base_pose()[2] + path.turn0, w_max, tol_yaw, timeout)
            i, sgn = 0, (-1.0 if path.reverse else 1.0)
            while True:
                x, y, yaw = robot.base_pose()
                win = path.pts[i:i + 40]
                d = np.hypot(win[:, 0] - x, win[:, 1] - y)
                i += int(np.argmin(d))
                if float(d.min()) > max_err:
                    raise PathAborted(f"{float(d.min()) * 100:.0f} cm off the path (slipping, or pushed?)")
                ahead = (gx - x) * math.cos(path.end_yaw) + (gy - y) * math.sin(path.end_yaw)   # left, along the base
                rem = path.length - path.cum[i]
                if rem < 0.05 or i == len(path.pts) - 1:
                    # last few cm: creep along the goal heading until the distance is right
                    if abs(ahead) < tol_xy:
                        break
                    v = math.copysign(min(v_max, max(0.01, 1.0 * abs(ahead))), ahead)
                    w = max(-w_max, min(w_max, 1.5 * _wrap(path.end_yaw - yaw)))
                else:
                    j = int(np.searchsorted(path.cum, path.cum[i] + lookahead))
                    tx, ty = path.pts[min(j, len(path.pts) - 1)]
                    c, s = math.cos(yaw), math.sin(yaw)
                    dx, dy = c * (tx - x) + s * (ty - y), -s * (tx - x) + c * (ty - y)
                    dx, dy = sgn * dx, sgn * dy                  # in the frame of the way it drives
                    curv = 2.0 * dy / max(1e-6, dx * dx + dy * dy)
                    speed = v_max * min(1.0, 0.25 + rem / 0.3)
                    if abs(speed * curv) > w_max:
                        speed = w_max / abs(curv)
                    v, w = sgn * speed, speed * curv
                robot.drive_velocity(v, w)
                yield
                t += robot.dt
                if t > timeout:
                    raise PathAborted(f"didn't finish the {path.length:.2f} m path in {timeout:.0f} s")
        for _ in range(2):                    # turn to the goal heading; once more if it coasted past
            yield from _rotate_to(robot, gyaw, w_max, tol_yaw, timeout)
            robot.drive_velocity(0.0, 0.0)
            for _ in range(max(1, int(0.3 / robot.dt))):
                yield
            if abs(_wrap(gyaw - robot.base_pose()[2])) < tol_yaw:
                break
    finally:
        robot.stop_base()
    x, y, yaw = robot.base_pose()
    return math.hypot(gx - x, gy - y), abs(_wrap(gyaw - yaw))
