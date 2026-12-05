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

# Stretch seen from above, in base_link, in its travel pose: measured on the MuJoCo model. Base
# (wheels included) x -0.276..0.052, y +-0.209; the folded wrist/gripper (yaw 4.0) adds x up to
# +0.11 and y down to -0.242 on the arm side.
FOOTPRINT = (-0.28, 0.12, -0.25, 0.21)      # x_min, x_max, y_min, y_max
# The stowed gripper (wrist straight out along the arm, arm in, lift high: pickup_task's travel
# pose), and a held bottle, stick out on the arm side (-y) ABOVE table height. They're checked only
# against the map's HIGH layer (obstacles reaching above HIGH_Z: people, walls, shelves), so the
# gripper can pass over a table top while the base stays clear of the table.
ARM_BOX = (-0.10, 0.06, -0.52, -0.15)        # x_min, x_max, y_min, y_max (base frame)
HIGH_Z = 0.80                                # m: the travel pose keeps the gripper / bottle above this


class LocalMap:
    # Evidence per cell, from each frame (add_points call): +min(points, PER_FRAME) where obstacle
    # points land, -1 where only FLOOR is seen, capped at MAX_HITS. So a person who walks away is
    # erased after a few frames of seeing the floor where they stood; on the real robot the map
    # otherwise kept everyone who had walked past as a wall (the planner found no spot at all).
    PER_FRAME, MAX_HITS, FLOOR_BAND = 2.0, 6.0, 0.10

    def __init__(self, size=6.0, res=0.04, z_min=0.06, z_max=1.6, center=(0.0, 0.0), high_z=HIGH_Z):
        self.res, self.size = res, size
        self.n = int(round(size / res))
        self.origin = np.array(center, float) - size / 2
        self.hits = np.zeros((self.n, self.n), np.float32)       # anything between z_min and z_max
        self.high = np.zeros((self.n, self.n), np.float32)       # ...that reaches above high_z
        self.z_min, self.z_max, self.high_z = z_min, z_max, high_z
        self._ver = 0                                            # bumps on every change (caches)

    def clear(self):
        self.hits[:] = 0
        self.high[:] = 0
        self._ver += 1

    def cell(self, x, y):
        i = int((x - self.origin[0]) / self.res)
        j = int((y - self.origin[1]) / self.res)
        return i, j

    def _cells(self, p):
        ij = np.floor((p[:, :2] - self.origin) / self.res).astype(int)
        ok = (ij >= 0).all(1) & (ij < self.n).all(1)
        return ij[ok]

    def add_points(self, pts, ignore=(), ignore_r=0.08):
        """pts: Nx3 in the fixed frame, ONE frame's worth. Points between z_min and z_max are
        obstacles; points within FLOOR_BAND of the floor (below z_min) are free floor."""
        pts = np.asarray(pts, float)
        if pts.size == 0:
            return
        keep = (pts[:, 2] > self.z_min) & (pts[:, 2] < self.z_max)
        for c in ignore:
            keep &= np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]) > ignore_r
        count = np.zeros_like(self.hits)
        ij = self._cells(pts[keep])
        np.add.at(count, (ij[:, 0], ij[:, 1]), 1.0)
        count_high = np.zeros_like(self.hits)
        ij = self._cells(pts[keep & (pts[:, 2] > self.high_z)])
        np.add.at(count_high, (ij[:, 0], ij[:, 1]), 1.0)
        floor = np.zeros(self.hits.shape, bool)
        fl = self._cells(pts[(pts[:, 2] <= self.z_min) & (pts[:, 2] > -self.FLOOR_BAND)])
        floor[fl[:, 0], fl[:, 1]] = True
        floor &= count == 0                                  # floor seen, and nothing on it this frame
        self.hits += np.minimum(count, self.PER_FRAME)
        self.hits[floor] -= 1.0
        np.clip(self.hits, 0.0, self.MAX_HITS, out=self.hits)
        self.high += np.minimum(count_high, self.PER_FRAME)
        self.high[floor] -= 1.0
        np.clip(self.high, 0.0, self.MAX_HITS, out=self.high)
        self._ver += 1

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

    def clear_disk(self, x, y, r):
        """Forget obstacles within r of (x, y) (the robot's own body seen by its head camera)."""
        i0, j0 = self.cell(x, y)
        k = int(math.ceil(r / self.res))
        ii, jj = np.mgrid[-k:k + 1, -k:k + 1]
        m = (ii ** 2 + jj ** 2) * self.res ** 2 <= r * r
        ii, jj = ii[m] + i0, jj[m] + j0
        ok = (ii >= 0) & (ii < self.n) & (jj >= 0) & (jj < self.n)
        self.hits[ii[ok], jj[ok]] = 0
        self.high[ii[ok], jj[ok]] = 0
        self._ver += 1

    def clear_box(self, x, y, yaw, box, margin=0.0):
        """Forget obstacles inside box (x_min, x_max, y_min, y_max, in the frame of a robot at
        x, y, yaw) grown by margin: the robot's own base, corners included (a disk that fits
        inside the corners left the robot's back corners mapped, and every turn was refused)."""
        x0, x1, y0, y1 = box
        r = math.hypot(max(-x0, x1), max(-y0, y1)) + margin
        i0, j0 = self.cell(x - r, y - r)
        i1, j1 = self.cell(x + r, y + r)
        i0, j0, i1, j1 = max(i0, 0), max(j0, 0), min(i1 + 1, self.n), min(j1 + 1, self.n)
        if i0 >= i1 or j0 >= j1:
            return
        ii, jj = np.mgrid[i0:i1, j0:j1]
        dx = self.origin[0] + (ii + 0.5) * self.res - x
        dy = self.origin[1] + (jj + 0.5) * self.res - y
        c, s = math.cos(yaw), math.sin(yaw)
        bx, by = c * dx + s * dy, -s * dx + c * dy
        m = (bx >= x0 - margin) & (bx <= x1 + margin) & (by >= y0 - margin) & (by <= y1 + margin)
        self.hits[ii[m], jj[m]] = 0
        self.high[ii[m], jj[m]] = 0
        self._ver += 1

    def clear_capsule(self, a, b, r):
        """Forget obstacles within r of the segment a-b (the robot's own arm, seen by its head)."""
        a, b = np.asarray(a[:2], float), np.asarray(b[:2], float)
        lo, hi = np.minimum(a, b) - r, np.maximum(a, b) + r
        i0, j0 = self.cell(*lo)
        i1, j1 = self.cell(*hi)
        i0, j0, i1, j1 = max(i0, 0), max(j0, 0), min(i1 + 1, self.n), min(j1 + 1, self.n)
        if i0 >= i1 or j0 >= j1:
            return
        ii, jj = np.mgrid[i0:i1, j0:j1]
        px = self.origin[0] + (ii + 0.5) * self.res
        py = self.origin[1] + (jj + 0.5) * self.res
        ab = b - a
        t = np.clip(((px - a[0]) * ab[0] + (py - a[1]) * ab[1]) / max(1e-9, ab @ ab), 0, 1)
        d = np.hypot(px - (a[0] + t * ab[0]), py - (a[1] + t * ab[1]))
        self.hits[ii[d <= r], jj[d <= r]] = 0
        self.high[ii[d <= r], jj[d <= r]] = 0
        self._ver += 1

    def occupied(self, min_hits=2):
        return self.hits >= min_hits

    def occupied_high(self, min_hits=2):
        """Obstacles reaching above high_z (what the stowed gripper, sticking out above table
        height, could hit). Cached until the map changes."""
        key = (self._ver, min_hits, id(self.high))
        if getattr(self, "_hi_key", None) != key:
            self._hi, self._hi_key = self.high >= min_hits, key
        return self._hi

    def inflated(self, radius, occ=None):
        """Obstacles grown by `radius` (m): a circle of that radius is clear where this is False."""
        import cv2
        occ = self.occupied() if occ is None else occ
        k = int(math.ceil(radius / self.res))
        disk = (np.hypot(*np.mgrid[-k:k + 1, -k:k + 1]) <= radius / self.res).astype(np.uint8)
        return cv2.dilate(occ.astype(np.uint8), disk) > 0

    def _lookup(self, grid, xs, ys):
        i = ((np.asarray(xs) - self.origin[0]) / self.res).astype(int)
        j = ((np.asarray(ys) - self.origin[1]) / self.res).astype(int)
        inside = (i >= 0) & (i < self.n) & (j >= 0) & (j < self.n)
        out = np.zeros(np.shape(i), bool)
        out[inside] = grid[i[inside], j[inside]]
        return out

    def _box_hits(self, grid, box, x, y, yaw, margin):
        x0, x1, y0, y1 = box
        c, s = math.cos(yaw), math.sin(yaw)
        step = self.res / 2
        bx, by = np.meshgrid(np.arange(x0 - margin, x1 + margin + 1e-9, step),
                             np.arange(y0 - margin, y1 + margin + 1e-9, step))
        return self._lookup(grid, x + c * bx - s * by, y + s * bx + c * by).any()

    def free_footprint(self, x, y, yaw, margin=0.05, occ=None):
        """Is the robot clear at pose (x, y, yaw)? The base against every obstacle, the stowed
        gripper (ARM_BOX) against the high ones only."""
        occ = self.occupied() if occ is None else occ
        if self._box_hits(occ, FOOTPRINT, x, y, yaw, margin):
            return False
        return not self._box_hits(self.occupied_high(), ARM_BOX, x, y, yaw, margin)

    def free_turn(self, x, y, margin=0.04, occ=None):
        """Can the base turn in place at (x, y)? (its sweep is a circle)"""
        return not self._lookup(self._turn_grid(margin, occ), [x], [y])[0]

    def free_rotation(self, x, y, yaw_from, yaw_to, margin=0.04, occ=None, step=math.radians(5)):
        """Can the base turn in place at (x, y) from yaw_from to yaw_to (the shorter way, as
        drive_route turns)? Checks the footprint along the arc it sweeps, not the full circle:
        next to a table the full circle is blocked though a quarter turn fits."""
        occ = self.occupied() if occ is None else occ
        d = (yaw_to - yaw_from + math.pi) % (2 * math.pi) - math.pi
        n = max(1, int(math.ceil(abs(d) / step)))
        return all(self.free_footprint(x, y, yaw_from + d * k / n, margin=margin, occ=occ) for k in range(n + 1))

    def _turn_grid(self, margin, occ):
        key = (margin, id(occ), self._ver)
        if getattr(self, "_tg_key", None) != key:
            r = _radius(FOOTPRINT) + margin
            self._tg = self.inflated(r, self.occupied() if occ is None else occ) | \
                self.inflated(_radius(ARM_BOX) + margin, self.occupied_high())
            self._tg_key = key
        return self._tg

    def free_path(self, a, b, occ=None):
        """Straight drive from base pose a=(x, y, yaw) to point b, facing the way it drives."""
        # while driving straight the base sweeps its footprint along the line: checked with the
        # footprint's half-width (+3 cm) around the path's centerline, a point lookup per step
        g = self._path_grid(occ)
        n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / (self.res / 2)))
        s = np.linspace(0, 1, n + 1)
        return not self._lookup(g, a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1])).any()

    def _path_grid(self, occ):
        key = (id(occ), self._ver)
        if getattr(self, "_pg_key", None) != key:
            x0, x1, y0, y1 = FOOTPRINT
            self._pg = self.inflated(max(abs(y0), abs(y1)) + 0.03, self.occupied() if occ is None else occ) | \
                self.inflated(max(abs(ARM_BOX[2]), abs(ARM_BOX[3])) + 0.03, self.occupied_high())
            self._pg_key = key
        return self._pg


def _radius(box):
    """Farthest corner of a base-frame box from the base center (its sweep when turning in place)."""
    x0, x1, y0, y1 = box
    return max(math.hypot(a, b) for a in (x0, x1) for b in (y0, y1))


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


def plan_base_route(grid, bottle_xy, robot_pose, reach, step_deg=15, via_radii=(0.9, 1.3, 1.7), via_step_deg=20,
                    reach_cost=1.0):
    """Where to put the base, and how to get there: a list of waypoints (x, y) to drive
    through (turn to face each, drive straight) ending at the grasp pose (x, y, yaw).
    Tries every approach direction around the bottle; if the straight drive there is
    blocked (the bottle is across the table), one waypoint around the obstacle.
    `reach` (m, base center to the bottle) is one value or several, preferred first: a longer
    one stands the base further back, for a bottle further onto the table. Each extra meter
    costs `reach_cost`. Returns (waypoints, final_pose) or None. Cost: driving distance + turning."""
    occ = grid.occupied()
    rx, ry, ryaw = robot_pose
    bx, by = bottle_xy
    reaches = [reach] if np.isscalar(reach) else list(reach)
    vias = [(bx + r * math.cos(math.radians(a)), by + r * math.sin(math.radians(a)))
            for r in via_radii for a in range(0, 360, via_step_deg)]
    vias = [v for v in vias if grid.free_turn(v[0], v[1], occ=occ)]
    best, best_cost = None, float("inf")
    for rc in reaches:
        for k in range(int(360 / step_deg)):
            a = math.radians(k * step_deg)
            x, y, yaw = grasp_pose_for(bottle_xy, a, rc)
            if not grid.free_footprint(x, y, yaw, occ=occ):
                continue
            routes = []
            if math.hypot(x - rx, y - ry) < 0.03 or grid.free_path((rx, ry, ryaw), (x, y), occ=occ):
                routes.append([])
            else:
                for v in vias:
                    if grid.free_path((rx, ry, ryaw), v, occ=occ) and \
                            grid.free_path((v[0], v[1], 0.0), (x, y), occ=occ):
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
                # the last turn, at the grasp pose next to the table: only the arc it sweeps
                if not grid.free_rotation(x, y, heading, yaw, occ=occ):
                    continue
                turns += _turn_cost(heading, yaw)
                cost = dist + 0.15 * turns + reach_cost * abs(rc - reaches[0])
                if cost < best_cost:
                    best, best_cost = (list(wps), (x, y, yaw)), cost
    return best


def plan_base_pose(grid, bottle_xy, robot_pose, reach, **kw):
    """Just the final grasp pose of plan_base_route (None if there's no clear route)."""
    r = plan_base_route(grid, bottle_xy, robot_pose, reach, **kw)
    return None if r is None else r[1]


def map_to_msg(m: LocalMap, frame, stamp=None, high=False):
    """nav_msgs/OccupancyGrid (row-major, x fastest) of the map's obstacles."""
    from nav_msgs.msg import OccupancyGrid
    msg = OccupancyGrid()
    msg.header.frame_id = frame
    if stamp is not None:
        msg.header.stamp = stamp
    msg.info.resolution = float(m.res)
    msg.info.width = msg.info.height = int(m.n)
    msg.info.origin.position.x, msg.info.origin.position.y = float(m.origin[0]), float(m.origin[1])
    msg.info.origin.orientation.w = 1.0
    grid = m.occupied_high() if high else m.occupied()
    msg.data = (grid.T.astype(np.int8) * 100).ravel().tolist()     # our grid is [i(x), j(y)]
    return msg


def map_from_msg(msg, high_msg=None):
    """LocalMap from /bottle/obstacles (and /bottle/obstacles_high, the high layer: without it the
    stowed gripper is checked against nothing)."""
    n, h = msg.info.width, msg.info.height
    g = LocalMap(size=n * msg.info.resolution, res=msg.info.resolution)
    g.n = n
    g.origin = np.array([msg.info.origin.position.x, msg.info.origin.position.y])
    g.hits = (np.array(msg.data, np.int8).reshape(h, n).T > 50).astype(np.float32) * 2
    g.high = np.zeros_like(g.hits)
    if high_msg is not None and len(high_msg.data) == len(msg.data):
        g.high = (np.array(high_msg.data, np.int8).reshape(h, n).T > 50).astype(np.float32) * 2
    return g
