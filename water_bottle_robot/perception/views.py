"""
Upright views: rotate a camera image by a multiple of 90 deg so that "up" in the
world points up in the image.

Stretch's head camera (D435i) is mounted on its side, so a standing bottle lies
sideways in the raw image. YOLO is trained on upright objects, and the width-based
distance in bottle_geometry assumes the bottle's axis runs along the image's
columns. So every camera image goes through an UprightView first; detections and
3D points are computed in the rotated ("virtual") camera and mapped back.

A 90 deg counter-clockwise turn of the image (np.rot90, k=1) is a rotation of the
camera's optical frame about its z axis: a point (x, y, z) in the real camera is
(y, -x, z) in the rotated one.
"""
from dataclasses import dataclass

import numpy as np

from water_bottle_robot.perception.bottle_geometry import Intrinsics


def _rot_point(p, k):
    """Real-camera point -> rotated-camera point, for k quarter turns (CCW image)."""
    x, y, z = p
    for _ in range(k % 4):
        x, y = y, -x
    return np.array([x, y, z], float)


def _unrot_point(p, k):
    x, y, z = p
    for _ in range(k % 4):
        x, y = -y, x
    return np.array([x, y, z], float)


def quarter_turns_for_up(up):
    """How many CCW quarter turns make `up` (a direction in the camera optical frame)
    point to the top of the image (-y). None if `up` is (nearly) along the view axis."""
    if up is None:
        return 0
    u = np.array(up[:2], float)
    if np.linalg.norm(u) < 0.2:
        return None   # looking straight up or down: no "up" in the image
    best, best_dot = 0, -2.0
    for k in range(4):
        d = _rot_point((u[0], u[1], 0.0), k)[:2]
        dot = -d[1] / np.linalg.norm(d)
        if dot > best_dot:
            best, best_dot = k, dot
    return best


@dataclass
class UprightView:
    k: int                 # CCW quarter turns applied to the image
    K: Intrinsics          # intrinsics of the rotated image
    K_raw: Intrinsics

    @classmethod
    def make(cls, K: Intrinsics, up):
        k = quarter_turns_for_up(up)
        k = 0 if k is None else k
        Kr = K
        for _ in range(k):
            # CCW turn: new u = old v, new v = (W - 1) - old u
            Kr = Intrinsics(fx=Kr.fy, fy=Kr.fx, cx=Kr.cy, cy=(Kr.width - 1) - Kr.cx,
                            width=Kr.height, height=Kr.width)
        return cls(k, Kr, K)

    def image(self, img):
        return np.ascontiguousarray(np.rot90(img, self.k)) if self.k else img

    def up(self, up_raw):
        return None if up_raw is None else tuple(_rot_point(up_raw, self.k))

    def point_to_raw(self, p):
        return tuple(_unrot_point(p, self.k))

    def point_from_raw(self, p):
        return tuple(_rot_point(p, self.k))

    def box_from_raw(self, box):
        """Box in the raw image -> box in the rotated image."""
        x1, y1, x2, y2 = box[:4]
        W, H = self.K_raw.width, self.K_raw.height
        out = []
        for u, v in [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]:
            w_i = W
            for i in range(self.k):
                u, v = v, (w_i - 1) - u          # one CCW turn: new u = old v, new v = (W - 1) - old u
                w_i = H if w_i == W else W
            out.append((u, v))
        us, vs = zip(*out)
        return (min(us), min(vs), max(us), max(vs))

    def box_to_raw(self, box):
        """Box in the rotated image -> box in the raw image."""
        x1, y1, x2, y2 = box[:4]
        corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        W, H = self.K_raw.width, self.K_raw.height
        out = []
        for u, v in corners:
            for i in range(self.k):
                # undo one CCW turn, in the size the image had at that step
                w_i = (W if (self.k - 1 - i) % 2 == 0 else H)
                u, v = (w_i - 1) - v, u
            out.append((u, v))
        us, vs = zip(*out)
        return (min(us), min(vs), max(us), max(vs))
