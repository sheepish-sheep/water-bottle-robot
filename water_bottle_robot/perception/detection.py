"""
Bottle detectors: image in, bottle detections out. Interchangeable, chosen by a
short spec string (so a ROS parameter or a command-line flag can pick one):

    yolo:yolo11n_320_openvino_model          YOLO (COCO "bottle"), any ultralytics format:
    yolo:yolo11n.pt@320                       .pt (PyTorch), .onnx, or an OpenVINO model folder.
                                              "@320" = input size (default 320, see below).
    yolo:best.pt@320#0                        "#0" = class id to keep (a model fine-tuned on your
                                              bottle: 0; COCO "bottle" = 39, the default).
    aruco:10                                  an ArUco marker (DICT_6X6_250, Stretch's dictionary)
    aruco:10,11@0.03                          on the bottle; "@0.03" = marker side (m).
    aruco:20@0.12/0,0.12,0.11                 a marker NEXT TO the bottle (a "coaster"/mat marking a
                                              fixed spot): "/x,y,z" = the bottle's axis point in the
                                              marker's frame (x right, y up in the printed image,
                                              z out of the paper), m.
    aruco:10,11,12@0.02/curved=0.0235,dict=4  small markers TAPED on the bottle (bent around it):
                                              their corners are a rectangle as wide as the chord, so
                                              the pose is exact (no flatness needed). dict=4: DICT_4X4_50
                                              (fewer, bigger cells: decodes smaller and more curved).
    aruco:10@0.04/behind=0.03,below=0.035     markers on a collar around the bottle: its axis is
                                              `behind` the card and `below` it (along gravity, so it
                                              doesn't matter which way the card was taped on).
    color:35-85                               a colored sleeve/tape: hue range (OpenCV 0-180),
    color:35-85@100                           "@100" = minimum saturation.
    color:35-85@80,30                         ",30" = minimum brightness (default 60).

Which to use (measured on the VM, 4 ARM cores; the robot's Intel NUC 12 is faster
and OpenVINO is built for it):

    yolov8n  PyTorch  640 px   0.8 fps     <- what gripper_bottle_detector ran before
    yolov8n  OpenVINO 320 px    26 fps
    yolo11n  OpenVINO 320 px    46 fps     <- default for YOLO
    ArUco / color                ~1-3 ms   <- for a bottle you prepare (marker / sleeve)

Most of the YOLO speed-up is the input size: the gripper camera's frames are only
424x240, and 640 px pads them to 640x640, ~4x the work of 320. Export once with
`ros2 run water_bottle_robot export_detector` (see tools/export_detector.py).
"""
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

COCO_BOTTLE = 39


@dataclass
class Detection:
    box: Tuple[float, float, float, float]   # x1, y1, x2, y2 (px) in the image given to detect()
    score: float
    label: str = "bottle"
    # The bottle's AXIS point in the camera optical frame (m), when the detector measures it
    # itself (ArUco does, from the marker's pose). Otherwise the geometry estimates it.
    point: Optional[Tuple[float, float, float]] = None
    extra: dict = field(default_factory=dict)


class Detector:
    """detect(bgr, K) -> [Detection]. K (Intrinsics) is only needed by detectors that
    measure 3D themselves."""
    name = "detector"
    fixed_cost = False   # True: cheap enough to run on every frame

    def detect(self, bgr, K=None):
        raise NotImplementedError


class YoloDetector(Detector):
    """Ultralytics YOLO, any backend it supports (PyTorch .pt, ONNX, OpenVINO folder)."""
    name = "yolo"

    def __init__(self, model="yolo11n.pt", imgsz=320, conf=0.25, device=None, classes=(COCO_BOTTLE,)):
        from ultralytics import YOLO   # only on machines that run YOLO
        self.model = YOLO(model, task="detect")
        self.imgsz, self.conf, self.device, self.classes = imgsz, conf, device, list(classes)

    def detect(self, bgr, K=None):
        kw = {"device": self.device} if self.device else {}
        res = self.model(bgr, imgsz=self.imgsz, classes=self.classes, conf=self.conf, verbose=False, **kw)[0]
        boxes = res.boxes.xyxy.cpu().numpy() if hasattr(res.boxes.xyxy, "cpu") else np.asarray(res.boxes.xyxy)
        scores = res.boxes.conf.cpu().numpy() if hasattr(res.boxes.conf, "cpu") else np.asarray(res.boxes.conf)
        return [Detection(tuple(float(v) for v in b), float(s)) for b, s in zip(boxes, scores)]


class ArucoDetector(Detector):
    """An ArUco marker taped on the bottle. Gives the bottle's axis point directly: the
    marker's pose (solvePnP) moved back by the bottle's radius along the marker's normal."""
    name = "aruco"
    fixed_cost = True

    def __init__(self, ids=(10,), marker_size=0.03, bottle_radius=0.0235, dictionary="DICT_6X6_250",
                 offset=None, behind=None, below=0.0, curved=None):
        import cv2
        self.cv2 = cv2
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.det = cv2.aruco.ArucoDetector(d, params)
        self.ids, self.size, self.radius = set(ids), marker_size, bottle_radius
        self.offset = None if offset is None else np.asarray(offset, float)
        self.behind, self.below = behind, below
        self.up = None             # world "up" in the camera frame; set by the pipeline each frame
        s = marker_size / 2.0
        # marker corners in its own frame (OpenCV order: top-left, top-right, bottom-right, bottom-left)
        self.obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float32)
        self.curved = curved
        if curved:
            # taped on a cylinder of radius `curved`: the marker wraps th = size / r; its corners are
            # in one plane, a rectangle `chord` wide and `size` tall, r*cos(th/2) in front of the axis
            th = marker_size / curved
            hw = curved * np.sin(th / 2)
            self.obj = np.array([[-hw, s, 0], [hw, s, 0], [hw, -s, 0], [-hw, -s, 0]], np.float32)
            self.behind = curved * np.cos(th / 2)

    def detect(self, bgr, K=None):
        cv2 = self.cv2
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        corners, ids, _ = self.det.detectMarkers(gray)
        out = []
        if ids is None:
            return out
        for c, i in zip(corners, ids.ravel()):
            if int(i) not in self.ids:
                continue
            pts = c.reshape(4, 2)
            x1, y1 = pts.min(0)
            x2, y2 = pts.max(0)
            point = None
            if K is not None:
                Km = np.array([[K.fx, 0, K.cx], [0, K.fy, K.cy], [0, 0, 1]], np.float64)
                ok, rvec, tvec = cv2.solvePnP(self.obj, pts.astype(np.float32), Km, None,
                                              flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if ok:
                    R, _ = cv2.Rodrigues(rvec)
                    if self.offset is not None:          # marker beside the bottle: a fixed offset from it
                        axis = tvec.ravel() + R @ self.offset
                    else:                                # marker on the bottle: its axis is behind the marker
                        normal = R[:, 2]                 # out of the marker, toward the camera
                        if normal[2] > 0:                # IPPE ambiguity: the normal must face the camera
                            normal = -normal
                        depth = self.radius if self.behind is None else self.behind
                        axis = tvec.ravel() - depth * normal
                        if self.below and self.up is not None:
                            axis = axis - self.below * np.asarray(self.up, float) / np.linalg.norm(self.up)
                    point = tuple(float(v) for v in axis)
                    # pose error grows with distance / marker size in pixels (~0.6 px of corner noise),
                    # and a marker BESIDE the bottle turns its small angle error into position error
                    side_px = max(4.0, float(np.mean(np.linalg.norm(pts - np.roll(pts, 1, axis=0), axis=1))))
                    z = float(axis[2])
                    lever = float(np.linalg.norm(self.offset)) if self.offset is not None else abs(self.below)
                    sxy = 0.003 + z * 0.5 / K.fx + 0.04 * lever
                    sz = 0.004 + z * 0.6 / side_px + 0.04 * lever
            extra = {"corners": pts.tolist()}
            if point is not None:
                extra["sigma"] = (sxy, sxy, sz)
            out.append(Detection((float(x1), float(y1), float(x2), float(y2)), 1.0, f"aruco{int(i)}", point, extra))
        return out


class ColorDetector(Detector):
    """A colored sleeve or tape band on the bottle: the largest blob in a hue range."""
    name = "color"
    fixed_cost = True

    def __init__(self, hue=(35, 85), min_sat=100, min_val=60, min_area=150):
        import cv2
        self.cv2 = cv2
        self.hue, self.min_sat, self.min_val, self.min_area = hue, min_sat, min_val, min_area

    def detect(self, bgr, K=None):
        cv2 = self.cv2
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        lo, hi = self.hue
        if lo <= hi:
            mask = cv2.inRange(hsv, (lo, self.min_sat, self.min_val), (hi, 255, 255))
        else:   # wraps around red
            mask = cv2.inRange(hsv, (lo, self.min_sat, self.min_val), (180, 255, 255)) | \
                   cv2.inRange(hsv, (0, self.min_sat, self.min_val), (hi, 255, 255))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        out = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area >= self.min_area:
                out.append(Detection((float(x), float(y), float(x + w), float(y + h)), min(1.0, area / 2000.0), "color"))
        return sorted(out, key=lambda d: -d.score)


class CallableDetector(Detector):
    """Wrap a function bgr -> [(x1, y1, x2, y2, score)] (tests, sim oracles)."""
    name = "callable"
    fixed_cost = True

    def __init__(self, fn, name="callable"):
        self.fn, self.name = fn, name

    def detect(self, bgr, K=None):
        out = []
        for d in self.fn(bgr):
            out.append(d if isinstance(d, Detection) else Detection(tuple(d[:4]), float(d[4]) if len(d) > 4 else 1.0))
        return out


def make_detector(spec, bottle_radius=0.0235):
    """Detector from a spec string (see the module docstring)."""
    kind, _, rest = spec.partition(":")
    arg, _, opt = rest.partition("@")
    if kind == "yolo":
        rest2, _, cls = rest.partition("#")
        arg, _, opt = rest2.partition("@")
        return YoloDetector(arg or "yolo11n.pt", imgsz=int(opt) if opt else 320,
                            classes=(int(cls),) if cls else (COCO_BOTTLE,))
    if kind == "aruco":
        ids = tuple(int(v) for v in arg.split(",")) if arg else (10,)
        size, _, off = opt.partition("/")
        kw = {}
        if "=" in off:                                       # behind=..,below=..,curved=..,dict=4
            kw = {k: float(v) for k, v in (p.split("=") for p in off.split(","))}
            if "dict" in kw:
                n = int(kw.pop("dict"))
                kw["dictionary"] = f"DICT_{n}X{n}_50" if n == 4 else f"DICT_{n}X{n}_250"
        elif off:
            kw["offset"] = tuple(float(v) for v in off.split(","))
        return ArucoDetector(ids, float(size) if size else 0.03, bottle_radius, **kw)
    if kind == "color":
        lo, _, hi = (arg or "35-85").partition("-")
        sat, _, val = opt.partition(",")
        return ColorDetector((int(lo), int(hi)), int(sat) if sat else 100, int(val) if val else 60)
    raise ValueError(f"unknown detector '{spec}' (yolo:..., aruco:..., color:...)")
