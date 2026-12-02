"""
A small local obstacle map from the head camera's depth, and a planner that picks
WHERE to put the base to grasp the bottle without driving into the table.

Without this, the robot approaches the bottle from wherever it happens to be: fine
when the bottle is on the near edge of a table, a collision when it's on the far
side. With it, the robot tries approach directions all around the bottle and takes
the cheapest one whose base footprint, and straight path there, are clear.

    grid = LocalMap()
    grid.add_depth(depth_m, K, R_cam, t_cam, ignore=[bottle_xy])      # every head frame
    pose = plan_base_pose(grid, bottle_xy, robot_pose, reach=0.665)    # (x, y, yaw) or None

Pure numpy, no ROS. Units: m, rad, a fixed frame (odom / the sim's world).
"""
import math

import numpy as np

# Stretch's base, seen from above: about 0.34 m long (x) by 0.33 m wide (y), centered near base_link
FOOTPRINT = (-0.25, 0.10, -0.17, 0.17)      # x_min, x_max, y_min, y_max in base_link (the mast/arm side included)


class LocalMap:
    def __init__(self, size=6.0, res=0.04, z_min=0.06, z_max=1.6, center=(0.0, 0.0)):
        self.res, self.size = res, size
        self.n = int(round(size / res))
        self.origin = np.array(center, float) - size / 2
        self.hits = np.zeros((self.n, self.n), np.float32)
        self.z_min, self.z_max = z_min, z_max

    def cell(self, x, y):
        i = int((x - self.origin[0]) / self.res)
        j = int((y - self.origin[1]) / self.res)
        return i, j

    def add_points(self, pts, ignore=(), ignore_r=0.08):
        """pts: Nx3 in the fixed frame. Points between z_min and z_max are obstacles."""
        pts = np.asarray(pts, float)
        keep = (pts[:, 2] > self.z_min) & (pts[:, 2] < self.z_max)
        for c in ignore:
            keep &= np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]) > ignore_r
        p = pts[keep]
        ij = ((p[:, :2] - self.origin) / self.res).astype(int)
        ok = (ij >= 0).all(1) & (ij < self.n).all(1)
        np.add.at(self.hits, (ij[ok, 0], ij[ok, 1]), 1.0)

    def add_depth(self, depth, K, R, t, ignore=(), stride=6, max_range=3.5):
        """depth: HxW (m) in a camera with intrinsics K, pose R (3x3), t (3,) in the fixed frame."""
        d = depth[::stride, ::stride]
        vs, us = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
        ok = np.isfinite(d) & (d > 0.15) & (d < max_range)
        z = d[ok]
        x = (us[ok] - K.cx) * z / K.fx
        y = (vs[ok] - K.cy) * z / K.fy
        cam = np.stack([x, y, z], 1)
        self.add_points(cam @ np.asarray(R).T + np.asarray(t), ignore)

    def occupied(self, min_hits=2):
        return self.hits >= min_hits

    def free_footprint(self, x, y, yaw, margin=0.05, occ=None):
        """Is the base's footprint at pose (x, y, yaw) clear?"""
        occ = self.occupied() if occ is None else occ
        x0, x1, y0, y1 = FOOTPRINT
        c, s = math.cos(yaw), math.sin(yaw)
        step = self.res / 2
        for bx in np.arange(x0 - margin, x1 + margin + 1e-9, step):
            for by in np.arange(y0 - margin, y1 + margin + 1e-9, step):
                i, j = self.cell(x + c * bx - s * by, y + s * bx + c * by)
                if 0 <= i < self.n and 0 <= j < self.n and occ[i, j]:
                    return False
        return True

    def free_turn(self, x, y, margin=0.04, occ=None):
        """Can the base turn in place at (x, y)? (its sweep is a circle)"""
        occ = self.occupied() if occ is None else occ
        x0, x1, y0, y1 = FOOTPRINT
        r = max(math.hypot(a, b) for a in (x0, x1) for b in (y0, y1)) + margin
        k = int(math.ceil(r / self.res))
        i0, j0 = self.cell(x, y)
        for di in range(-k, k + 1):
            for dj in range(-k, k + 1):
                if (di * self.res) ** 2 + (dj * self.res) ** 2 <= r * r:
                    i, j = i0 + di, j0 + dj
                    if 0 <= i < self.n and 0 <= j < self.n and occ[i, j]:
                        return False
        return True

    def free_path(self, a, b, occ=None):
        """Straight drive from base pose a=(x, y, yaw) to point b, facing the way it drives."""
        occ = self.occupied() if occ is None else occ
        yaw = math.atan2(b[1] - a[1], b[0] - a[0])
        n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.05))
        for k in range(n + 1):
            s = k / n
            if not self.free_footprint(a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1]), yaw, margin=0.03, occ=occ):
                return False
        return True


def grasp_pose_for(bottle_xy, approach, reach, gx=-0.021):
    """Base pose (x, y, yaw) that puts the bottle on the arm's line at `reach` (m, base center to
    the bottle along -y), approached from direction `approach` (rad, from the bottle toward the base)."""
    n = np.array([math.cos(approach), math.sin(approach)])
    yaw = math.atan2(-n[0], n[1])                       # base +y points away from the bottle: arm (-y) faces it
    c, s = math.cos(yaw), math.sin(yaw)
    off = np.array([c * gx - s * (-reach), s * gx + c * (-reach)])    # bottle's offset from base, in the world
    p = np.asarray(bottle_xy, float) - off
    return float(p[0]), float(p[1]), yaw


def _turn_cost(a, b):
    return abs((b - a + math.pi) % (2 * math.pi) - math.pi)


def plan_base_route(grid, bottle_xy, robot_pose, reach, step_deg=15, via_radii=(0.9, 1.3, 1.7), via_step_deg=20):
    """Where to put the base, and how to get there: a list of waypoints (x, y) to drive
    through (turn to face each, drive straight) ending at the grasp pose (x, y, yaw).
    Tries every approach direction around the bottle; if the straight drive there is
    blocked (the bottle is across the table), one waypoint around the obstacle.
    Returns (waypoints, final_pose) or None. Cost: driving distance + turning."""
    occ = grid.occupied()
    rx, ry, ryaw = robot_pose
    bx, by = bottle_xy
    vias = [(bx + r * math.cos(math.radians(a)), by + r * math.sin(math.radians(a)))
            for r in via_radii for a in range(0, 360, via_step_deg)]
    vias = [v for v in vias if grid.free_turn(v[0], v[1], occ=occ)]
    best, best_cost = None, float("inf")
    for k in range(int(360 / step_deg)):
        a = math.radians(k * step_deg)
        x, y, yaw = grasp_pose_for(bottle_xy, a, reach)
        if not grid.free_footprint(x, y, yaw, occ=occ) or not grid.free_turn(x, y, occ=occ):
            continue
        routes = []
        if math.hypot(x - rx, y - ry) < 0.03 or grid.free_path((rx, ry, ryaw), (x, y), occ=occ):
            routes.append([])
        else:
            for v in vias:
                if grid.free_path((rx, ry, ryaw), v, occ=occ) and grid.free_path((v[0], v[1], 0.0), (x, y), occ=occ):
                    routes.append([v])
        for wps in routes:
            pts = [(rx, ry)] + list(wps) + [(x, y)]
            dist = sum(math.hypot(q[0] - p[0], q[1] - p[1]) for p, q in zip(pts, pts[1:]))
            heading, turns = ryaw, 0.0
            for p, q in zip(pts, pts[1:]):
                if math.hypot(q[0] - p[0], q[1] - p[1]) > 0.03:
                    h = math.atan2(q[1] - p[1], q[0] - p[0])
                    turns += _turn_cost(heading, h)
                    heading = h
            turns += _turn_cost(heading, yaw)
            cost = dist + 0.15 * turns
            if cost < best_cost:
                best, best_cost = (list(wps), (x, y, yaw)), cost
    return best


def plan_base_pose(grid, bottle_xy, robot_pose, reach, **kw):
    """Just the final grasp pose of plan_base_route (None if there's no clear route)."""
    r = plan_base_route(grid, bottle_xy, robot_pose, reach, **kw)
    return None if r is None else r[1]
