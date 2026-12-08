"""
The last meter to the water fountain, after Nav2 has brought the robot as close as it can.

On the WVH map the fountain sits in a nook behind a keep-out (pink) strip, so Nav2 can't plan into
it: go_to_fountain drives to a STAGING spot at the nook's mouth (the fountain entry's x, y, yaw)
and then this module finishes the trip to the FINAL pose (the entry's `final`: where the robot was
parked by hand when the fountain was recorded), without Nav2:

  * map version (no camera): the final pose straight from the saved map coordinates;
  * camera version: the head camera finds an ArUco marker taped beside the fountain and the final
    pose is corrected by how far the marker appears to have moved since it was recorded. That
    cancels most of AMCL's error, the main source of a miss at the fountain.

Both then run the same careful controller (FinishController): turn toward the final spot, drive
straight to it slowly, turn to its heading. It never steers around anything: if the lidar sees
something in the corridor ahead (or within the turning circle when turning), it stops and reports
it, and go_to_fountain gives up after a while. Better to stop short than to squeeze past an
obstacle in a tight nook.

Pure numpy (cv2 only inside detect_marker), no ROS. Units: m, rad, map frame unless stated.
"""
import math
from dataclasses import dataclass

import numpy as np


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ---------- 2-D poses (x, y, yaw) ----------

def se2_compose(a, b):
    """Pose b expressed in a's frame, put into the world: a * b."""
    ax, ay, at = a
    bx, by, bt = b
    c, s = math.cos(at), math.sin(at)
    return (ax + c * bx - s * by, ay + s * bx + c * by, wrap(at + bt))


def se2_inverse(a):
    ax, ay, at = a
    c, s = math.cos(at), math.sin(at)
    return (-c * ax - s * ay, s * ax - c * ay, wrap(-at))


def corrected_final(final, marker_saved, marker_seen):
    """The final pose moved rigidly with the marker: if the marker now appears at `marker_seen`
    (map) but was at `marker_saved` when the final pose was recorded, AMCL's map frame has shifted
    by that much around the robot, and the fountain spot shifts with it."""
    rel = se2_compose(se2_inverse(marker_saved), final)       # final, in the marker's frame
    return se2_compose(marker_seen, rel)


def correction_size(final, corrected):
    """(distance m, angle rad) between the map final pose and the camera-corrected one."""
    return math.hypot(corrected[0] - final[0], corrected[1] - final[1]), abs(wrap(corrected[2] - final[2]))


# ---------- the controller ----------

@dataclass
class FinishParams:
    v_max: float = 0.08           # m/s: slow, it's the tight part
    v_min: float = 0.04           # m/s: smallest command that still moves the base
    w_max: float = 0.30           # rad/s
    w_min: float = 0.12           # rad/s: smallest turning command that still turns the base
    xy_tol: float = 0.05          # m: close enough to the final spot
    yaw_tol: float = math.radians(4)
    turn_first: float = math.radians(10)   # turn in place before driving if the spot is this far off
    half_width: float = 0.20      # m: half the base's width, for the corridor check
    front: float = 0.25           # m: base_link to the front of the base (incl. a margin)
    margin: float = 0.05          # m: extra clearance kept everywhere
    turn_radius: float = 0.30     # m: circle the base sweeps turning in place (base_link centred)
    self_min: float = 0.15        # m: lidar returns closer than this are the robot's own body


def blocked_ahead(points, dist, p, heading=0.0):
    """Lidar points (Nx2, base_link frame, x forward) inside the corridor the base sweeps driving
    `dist` m toward `heading` (rad, relative to its front: the target's direction, which it steers
    onto while driving). Returns the distance to the nearest one, or None if clear."""
    if points is None or not len(points):
        return None
    pts = np.asarray(points, float)
    pts = pts[np.hypot(pts[:, 0], pts[:, 1]) >= p.self_min]
    if heading:
        c, s = math.cos(heading), math.sin(heading)
        pts = np.c_[c * pts[:, 0] + s * pts[:, 1], -s * pts[:, 0] + c * pts[:, 1]]
    reach = dist + p.front + p.margin
    inside = (pts[:, 0] > 0.0) & (pts[:, 0] < reach) & (np.abs(pts[:, 1]) < p.half_width + p.margin)
    return float(pts[inside, 0].min()) if inside.any() else None


def blocked_turning(points, p):
    """Nearest lidar point inside the circle the base sweeps turning in place, or None."""
    if points is None or not len(points):
        return None
    d = np.hypot(*np.asarray(points, float).T)
    inside = (d < p.turn_radius + p.margin) & (d >= p.self_min)
    return float(d[inside].min()) if inside.any() else None


def _turn_cmd(err, p):
    w = max(-p.w_max, min(p.w_max, 1.2 * err))
    return math.copysign(max(abs(w), p.w_min), err)


class FinishController:
    """step(pose, points) -> (v, w, state). state: 'turn', 'drive', 'face', 'blocked: ...', 'done'.
    pose: (x, y, yaw) of base_link in the map; points: lidar points in base_link (Nx2)."""

    def __init__(self, target, params=None, reverse=False):
        """reverse: drive BACKWARD to the target when it's behind the robot (backing out of the
        fountain nook) instead of turning round in place first, which needs the whole turning
        circle clear."""
        self.target = tuple(target)
        self.p = params or FinishParams()
        self.reverse = reverse
        self.backing = None       # decided once, on the first step: drive the whole way backward?
        self.reached = False      # within xy_tol once: from then on only turn to the final heading

    def step(self, pose, points):
        p, (tx, ty, tyaw) = self.p, self.target
        x, y, yaw = pose
        d = math.hypot(tx - x, ty - y)
        if d <= p.xy_tol:
            self.reached = True
        if not self.reached:
            bearing = wrap(math.atan2(ty - y, tx - x) - yaw)      # where the target is, from the front
            if self.backing is None:
                self.backing = self.reverse and abs(bearing) > math.pi / 2
            # backing: steer the robot's REAR onto the target; err is then measured from the rear
            err = wrap(bearing - math.pi) if self.backing else bearing
            if abs(err) > p.turn_first:                       # line up first, in place
                near = blocked_turning(points, p)
                if near is not None:
                    return 0.0, 0.0, f"blocked: something {near:.2f} m away, too close to turn"
                return 0.0, _turn_cmd(err, p), "turn"
            near = blocked_ahead(points, d, p, bearing)       # the corridor it's about to drive through
            if near is not None:
                return 0.0, 0.0, f"blocked: something {near:.2f} m {'behind' if self.backing else 'ahead'}, in the way"
            v = max(p.v_min, min(p.v_max, 0.6 * d))
            w = max(-p.w_max, min(p.w_max, 1.5 * err))
            return (-v, w, "back") if self.backing else (v, w, "drive")
        err = wrap(tyaw - yaw)
        if abs(err) <= p.yaw_tol:
            return 0.0, 0.0, "done"
        near = blocked_turning(points, p)
        if near is not None:
            return 0.0, 0.0, f"blocked: something {near:.2f} m away, too close to turn"
        return 0.0, _turn_cmd(err, p), "face"


# ---------- ArUco marker (camera version) ----------

def detect_marker(bgr, K, D, marker_id, size, dictionary="DICT_6X6_250"):
    """Pose of ArUco `marker_id` (black square `size` m wide) in the camera's optical frame as a
    4x4 matrix (z out of the marker, toward the camera), or None. Works with OpenCV 4.x and 5.x."""
    import cv2
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    if hasattr(cv2.aruco, "ArucoDetector"):
        corners, ids, _ = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters()).detectMarkers(bgr)
    else:                                            # OpenCV < 4.7
        corners, ids, _ = cv2.aruco.detectMarkers(bgr, d)
    if ids is None:
        return None
    hits = [c for c, i in zip(corners, ids.ravel()) if int(i) == int(marker_id)]
    if not hits:
        return None
    h = size / 2.0     # corner order: top-left, top-right, bottom-right, bottom-left (marker frame: x right, y up)
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, hits[0].reshape(4, 2).astype(np.float64), np.asarray(K, np.float64),
                                  np.asarray(D, np.float64), flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return None
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(rvec)[0]
    T[:3, 3] = tvec.ravel()
    return T


def marker_pose_2d(T_map_marker):
    """(x, y, yaw) of a wall marker on the map: its centre, and yaw = the direction its face points
    (the marker's z axis, flattened). Also returns the centre's height z."""
    T = np.asarray(T_map_marker, float)
    zx, zy = T[0, 2], T[1, 2]
    return (float(T[0, 3]), float(T[1, 3]), math.atan2(zy, zx)), float(T[2, 3])


def average_poses(poses):
    """Mean of (x, y, yaw) poses (yaw averaged on the circle) and the largest xy spread from it (m)."""
    a = np.asarray(poses, float)
    mx, my = a[:, 0].mean(), a[:, 1].mean()
    myaw = math.atan2(np.sin(a[:, 2]).mean(), np.cos(a[:, 2]).mean())
    spread = float(np.hypot(a[:, 0] - mx, a[:, 1] - my).max())
    return (float(mx), float(my), myaw), spread
