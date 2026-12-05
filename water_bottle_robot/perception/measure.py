"""
One camera frame -> at most one bottle measurement (3D point + uncertainty, in that
camera's optical frame). Pure: no ROS, no model; the detector is passed in.

    pipeline = CameraPipeline("gripper", make_detector("yolo:..."), diameter=0.047)
    m = pipeline.process(bgr, K, up=up_in_camera, depth=depth_m_or_None)

Steps: upright view (views.py) -> detect (optionally in a crop around the last
detection, which helps far-away bottles in the head camera) -> pick the bottle
(stick with the one we had) -> 3D point:

  marker  ArUco gives the axis point from the marker's pose            sigma ~5 mm
  width   from the bottle's width in the image (bottle_geometry)        sigma ~ z * (2 px / width + 3%)
  depth   median depth inside the box + radius, ONLY when it agrees with the width
          estimate (clear plastic often shows the background through it)

The uncertainty matters: the tracker (localizer.py) weighs cameras by it, so the
close-up gripper camera dominates once the arm is near the bottle.
"""
import time
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

from water_bottle_robot.perception.bottle_geometry import Intrinsics, box_to_point
from water_bottle_robot.perception.views import UprightView


@dataclass
class Measurement:
    camera: str
    point: np.ndarray             # bottle axis (m), camera optical frame (the REAL camera, not rotated)
    sigma: np.ndarray             # 1-sigma along the camera's x, y, z (m)
    method: str                   # marker | width | depth | width+depth
    score: float
    box_raw: Tuple[float, float, float, float]   # box in the raw image (for drawing)
    stamp: float = 0.0
    extra: dict = field(default_factory=dict)


def depth_in_box(depth, box, frac=0.3, min_valid=20):
    """Median depth (m) of the central `frac` of the box, or None. depth: HxW float (m), 0/NaN = none."""
    x1, y1, x2, y2 = box[:4]
    cx, cy, hw, hh = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) * frac / 2, (y2 - y1) * frac / 2
    H, W = depth.shape[:2]
    r0, r1 = int(max(0, cy - hh)), int(min(H, cy + hh + 1))
    c0, c1 = int(max(0, cx - hw)), int(min(W, cx + hw + 1))
    patch = depth[r0:r1, c0:c1].astype(float).ravel()
    patch = patch[np.isfinite(patch) & (patch > 0.05)]
    return float(np.median(patch)) if patch.size >= min_valid else None


def ordered(dets, previous_box=None):
    """Detections in the order to try them: nearest the bottle we had (box center), else the most
    confident first."""
    if previous_box is not None:
        pu, pv = (previous_box[0] + previous_box[2]) / 2, (previous_box[1] + previous_box[3]) / 2
        return sorted(dets, key=lambda d: ((d.box[0] + d.box[2]) / 2 - pu) ** 2 + ((d.box[1] + d.box[3]) / 2 - pv) ** 2)
    return sorted(dets, key=lambda d: -d.score)


def pick(dets, previous_box=None):
    """Stay with the bottle we had (nearest box center), else the most confident."""
    if not dets:
        return None
    if previous_box is not None:
        pu, pv = (previous_box[0] + previous_box[2]) / 2, (previous_box[1] + previous_box[3]) / 2
        return min(dets, key=lambda d: ((d.box[0] + d.box[2]) / 2 - pu) ** 2 + ((d.box[1] + d.box[3]) / 2 - pv) ** 2)
    return max(dets, key=lambda d: d.score)


class CameraPipeline:
    def __init__(self, name, detector, diameter=0.047, crop=True, crop_scale=3.0, crop_min=160,
                 full_every=5, max_range=3.0, up_shift=0.0):
        self.name, self.detector, self.diameter = name, detector, diameter
        self.crop, self.crop_scale, self.crop_min, self.full_every = crop, crop_scale, crop_min, full_every
        self.max_range = max_range
        # Detectors see different parts of the bottle (a band near its bottom, markers at its middle):
        # move every measurement along world-up by this much so all of them mean the SAME point,
        # the middle of the bottle's axis (= bottle_height / 2 - the feature's height above its bottom)
        self.up_shift = up_shift
        self.last_box = None        # in the upright image
        self.frames = 0
        self.last_ms = 0.0          # detector time of the last frame

    def _detect(self, img, K):
        """Detect, in a crop around the last bottle when we have one (and every
        full_every-th frame on the whole image, to re-acquire)."""
        self.frames += 1
        use_crop = (self.crop and self.last_box is not None and not getattr(self.detector, "fixed_cost", False)
                    and self.frames % self.full_every != 0)
        if not use_crop:
            return self.detector.detect(img, K)
        H, W = img.shape[:2]
        x1, y1, x2, y2 = self.last_box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        side = max(self.crop_min, self.crop_scale * max(x2 - x1, y2 - y1))
        c0, r0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
        c1, r1 = int(min(W, cx + side / 2)), int(min(H, cy + side / 2))
        dets = self.detector.detect(img[r0:r1, c0:c1], None)
        for d in dets:
            b = d.box
            d.box = (b[0] + c0, b[1] + r0, b[2] + c0, b[3] + r0)
            # a box touching the crop's edge may be cut off by the crop, not the bottle's end
            d.extra["crop"] = (c0, r0, c1, r1)
        return dets

    def process(self, bgr, K: Intrinsics, up=None, depth=None, stamp=None, accept=None) -> Optional[Measurement]:
        """The bottle's measurement in this frame, or None. Every detection is tried (nearest the
        bottle we had first, then the most confident) until one makes a valid measurement that
        `accept(measurement)` (if given: the caller's own checks, e.g. not on the robot) takes.
        Taking only the first and dropping the frame when it failed missed the bottle on the robot
        whenever something else green was in view."""
        view = UprightView.make(K, up)
        self.last_view = view                     # for drawing the debug image upright
        img = view.image(bgr)
        up_v = view.up(up)
        if hasattr(self.detector, "up"):
            self.detector.up = up_v                               # for gravity-relative offsets (ArUco collar)
        t0 = time.perf_counter()
        dets = self._detect(img, view.K)
        self.last_ms = (time.perf_counter() - t0) * 1000
        self.last_count = len(dets)
        for d in ordered(dets, self.last_box):
            m = self._measure(d, view, up_v, depth, stamp)
            if m is not None and (accept is None or accept(m)):
                self.last_box = d.box
                return m
        self.last_box = None
        return None

    def _measure(self, d, view, up_v, depth, stamp):
        box_raw = view.box_to_raw(d.box)
        point, sigma, method = None, None, None
        if d.point is not None:                                   # marker pose
            point = np.array(d.point, float)       # rotated-camera frame, like the width estimate
            z = point[2]
            sigma = np.array(d.extra.get("sigma", (0.004 + 0.005 * z, 0.004 + 0.005 * z, 0.005 + 0.01 * z)), float)
            method = "marker"
        else:
            p = box_to_point(d.box, view.K, self.diameter, up_v)
            if p is not None:
                point = np.array(p, float)
                w = max(2.0, d.box[2] - d.box[0])
                z = point[2]
                sz = z * (2.0 / w + 0.03)                         # box edges +-2 px, diameter +-3%
                sxy = z * (2.0 / view.K.fx) + 0.002
                # y (height) is only the visible part's middle: loose
                sigma = np.array([sxy, sxy + 0.02, sz])
                method = "width"
            if depth is not None:
                dz = depth_in_box(np.rot90(depth, view.k) if view.k else depth, d.box)
                if dz is not None:
                    zd = dz + self.diameter / 2                   # surface -> axis
                    if point is None:                             # cut off at the image edge: depth only
                        u, v = (d.box[0] + d.box[2]) / 2, (d.box[1] + d.box[3]) / 2
                        point = np.array([(u - view.K.cx) * zd / view.K.fx, (v - view.K.cy) * zd / view.K.fy, zd])
                        sigma = np.array([0.01, 0.03, 0.02 + 0.02 * zd])
                        method = "depth"
                    elif d.label == "color" and zd > 1.6 * point[2]:
                        # an opaque colored patch much bigger than the band (a chair, a poster):
                        # its width says "near", its depth says "far". Not the bottle.
                        return None
                    elif abs(zd - point[2]) < 0.25 * point[2]:    # agrees: opaque enough, use both
                        sd = 0.01 + 0.01 * zd
                        wz, wd = 1 / sigma[2] ** 2, 1 / sd ** 2
                        z_f = (wz * point[2] + wd * zd) / (wz + wd)
                        point = point * (z_f / point[2])
                        sigma[2] = (wz + wd) ** -0.5
                        method = "width+depth"
        if point is None or not (0.03 < point[2] < self.max_range):
            return None
        if self.up_shift and up_v is not None:
            u = np.asarray(up_v, float)
            point = point + self.up_shift * u / np.linalg.norm(u)
        return Measurement(self.name, np.array(view.point_to_raw(point)), np.abs(np.array(view.point_to_raw(sigma))),
                           method, d.score, box_raw, time.time() if stamp is None else stamp,
                           {"detect_ms": self.last_ms, "label": d.label})
