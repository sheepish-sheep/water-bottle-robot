"""
"Get near, then finish precisely": pick a STAGING pose for a two-stage approach.

Some final moves need a precise controller that only works over a short, clear stretch: the
pickup's one smooth curve to the grasp pose (manipulation/base_path.py), later lining up at the
water fountain. When the robot can't start that controller from where it is (the bottle is
across a table, the fountain is around a corner), a general planner (Nav2) first takes it to a
staging pose: a clear spot ~0.5-1 m back from the goal, along the way the final controller
arrives, from which the final controller CAN run.

    st = choose_staging(grid, goals, robot_pose, can_finish)      # Staging or None
    # Nav2 to st.pose (tolerance ~0.1 m / 0.3 rad), then run the final controller

  grid        perception.occupancy.LocalMap of obstacles (odom); its free_footprint /
              free_rotation give the base's clearance
  goals       one goal pose (x, y, yaw) or several (any of them will do), preferred first
  can_finish  callable(pose) -> bool: "the final controller can start from here", e.g.
              lambda p: base_path.plan_smooth_path(grid, bottle, p, reaches) is not None
  approach    "both" (default) | "forward" | "reverse": how the final controller arrives at the
              goal. forward: driving along the goal's heading, so staging poses sit BEHIND it;
              reverse: backing in, so they sit in front.

Candidates are spread around that approach direction (spread_deg) at a few distances back
(distances). Each must:
  * have room to turn in place a full circle, with `margin` (Nav2 stops up to its xy tolerance
    away, and on Humble arrives at whatever heading the path ends with: local_nav.launch.py
    doesn't enforce the goal's heading, the caller turns in place). any_heading=False checks
    only the footprint through +-yaw_tol of the staging heading instead,
  * be reachable for Nav2: connected to the robot on the obstacle map inflated by Nav2's
    planning radius (nav_radius; the global costmap's robot_radius in launch/local_nav.launch.py),
  * pass can_finish (checked last, lazily, cheapest candidates first: it's the slow test).
Cost: the travel distance (along the map, not straight-line) + how far the candidate is off
the approach direction + its distance from the preferred one + the goal's rank.

Pure numpy/scipy, no ROS. Units: m, rad, the grid's frame (odom).
"""
import math
from dataclasses import dataclass

import numpy as np

# m: Nav2's planning radius around base_link (local_nav.launch.py, global costmap): the footprint's
# farthest corner (0.38 m) + 2 cm, so turning anywhere on a planned path can't swing the base's
# rear into something
NAV_RADIUS = 0.40


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class Staging:
    pose: tuple            # (x, y, yaw): where to send Nav2
    goal: tuple            # the goal pose it stages for
    cost: float
    travel: float          # m, the robot's path length there on the map (what Nav2 will roughly drive)
    checked: int = 0       # how many candidates went through can_finish (the slow test)

    def describe(self):
        x, y, yaw = self.pose
        return (f"staging pose ({x:.2f}, {y:.2f}) heading {math.degrees(yaw):.0f} deg, ~{self.travel:.1f} m away, "
                f"for the goal at ({self.goal[0]:.2f}, {self.goal[1]:.2f})")


def travel_field(grid, start_xy, radius=NAV_RADIUS, occ=None, start_search=0.4):
    """Path length (m) from start_xy to every cell of `grid` for a disk of `radius` (8-connected),
    inf where it can't go. If the start itself is inside the inflated obstacles (the robot
    parked next to a table), it starts from the nearest free cell within start_search m."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    occ = grid.occupied() if occ is None else occ
    free = ~grid.inflated(radius, occ)
    n, res = grid.n, grid.res
    i0, j0 = grid.cell(*start_xy)
    if not (0 <= i0 < n and 0 <= j0 < n):
        return np.full((n, n), np.inf)
    if not free[i0, j0]:
        k = int(math.ceil(start_search / res))
        ii, jj = np.mgrid[max(0, i0 - k):min(n, i0 + k + 1), max(0, j0 - k):min(n, j0 + k + 1)]
        ok = free[ii, jj]
        if not ok.any():
            return np.full((n, n), np.inf)
        d = np.hypot(ii - i0, jj - j0)
        d[~ok] = np.inf
        m = np.unravel_index(np.argmin(d), d.shape)
        i0, j0 = int(ii[m]), int(jj[m])
    idx = np.arange(n * n).reshape(n, n)
    rows, cols, w = [], [], []
    for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
        a = free[max(0, -di):n - max(0, di), max(0, -dj):n - max(0, dj)]
        b = free[max(0, di):n - max(0, -di) or None, max(0, dj):n - max(0, -dj) or None]
        both = a & b
        ia = idx[max(0, -di):n - max(0, di), max(0, -dj):n - max(0, dj)][both]
        ib = idx[max(0, di):n - max(0, -di) or None, max(0, dj):n - max(0, -dj) or None][both]
        rows += [ia, ib]
        cols += [ib, ia]
        w += [np.full(ia.size * 2, res * math.hypot(di, dj))]
    g = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(n * n, n * n)).tocsr()
    dist = dijkstra(g, directed=True, indices=int(idx[i0, j0]))
    return dist.reshape(n, n)


def _lookup(grid, field, x, y):
    i, j = grid.cell(x, y)
    if 0 <= i < grid.n and 0 <= j < grid.n:
        return float(field[i, j])
    return float("inf")


def candidates(goal, distances=(0.6, 0.8, 1.0), spread_deg=(0, 25, -25, 50, -50), approach="both"):
    """Staging poses around `goal`: (pose, |off-axis angle|, distance index). Forward arrival:
    behind the goal (along -heading), the base facing the goal; reverse: in front, backed toward it."""
    gx, gy, gyaw = goal
    out = []
    dirs = {"forward": [False], "reverse": [True], "both": [False, True]}[approach]
    for rev in dirs:
        back = gyaw + (0.0 if rev else math.pi)              # from the goal toward the staging pose
        for k, d in enumerate(distances):
            for s in spread_deg:
                a = back + math.radians(s)
                x, y = gx + d * math.cos(a), gy + d * math.sin(a)
                face = math.atan2(gy - y, gx - x)              # forward: face the goal
                yaw = _wrap(face + (math.pi if rev else 0.0))  # reverse: back toward it
                out.append(((x, y, yaw), abs(math.radians(s)), k))
    return out


def choose_staging(grid, goals, robot_pose, can_finish, distances=(0.6, 0.8, 1.0),
                   spread_deg=(0, 25, -25, 50, -50), approach="both", margin=0.10, any_heading=True, yaw_tol=0.35,
                   nav_radius=NAV_RADIUS, max_checks=40, off_axis_cost=0.4, distance_cost=0.3, rank_cost=0.05,
                   min_move=0.15):
    """The cheapest staging pose (see the module doc), or None. Candidates closer than min_move
    to the robot are skipped: if the final controller can't start here, it can't start there."""
    if len(goals) == 0:
        return None
    goals = [tuple(goals)] if np.isscalar(goals[0]) else [tuple(g) for g in goals]
    occ = grid.occupied()
    field = travel_field(grid, robot_pose[:2], nav_radius, occ)
    rx, ry = robot_pose[:2]
    cands = []
    seen = set()
    for rank, goal in enumerate(goals):
        for pose, off, k in candidates(goal, distances, spread_deg, approach):
            x, y, yaw = pose
            key = (round(x / grid.res), round(y / grid.res), round(yaw / 0.1))
            if key in seen or math.hypot(x - rx, y - ry) < min_move:
                continue
            seen.add(key)
            travel = _lookup(grid, field, x, y)
            if not np.isfinite(travel):
                continue
            cost = travel + off_axis_cost * off + distance_cost * k + rank_cost * rank
            cands.append((cost, len(cands), pose, goal, travel))
    cands.sort(key=lambda c: (c[0], c[1]))
    checked = 0
    for cost, _, pose, goal, travel in cands:
        x, y, yaw = pose
        if any_heading:
            if not grid.free_turn(x, y, margin=margin, occ=occ):
                continue
        elif not grid.free_rotation(x, y, yaw - yaw_tol, yaw + yaw_tol, margin=margin, occ=occ):
            continue
        if checked >= max_checks:
            break
        checked += 1
        if can_finish(pose):
            return Staging(tuple(float(v) for v in pose), goal, float(cost), float(travel), checked)
    return None
