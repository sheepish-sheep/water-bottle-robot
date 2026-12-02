"""Perception building blocks: upright views, measurements, detectors (ArUco/color), tracker.

    python3 -m pytest test/test_perception.py -q
"""
import math

import numpy as np
import pytest

from water_bottle_robot.perception.bottle_geometry import Intrinsics
from water_bottle_robot.perception.detection import ArucoDetector, CallableDetector, ColorDetector, make_detector
from water_bottle_robot.perception.localizer import BottleTracker, TrackerConfig, camera_to_fixed
from water_bottle_robot.perception.measure import CameraPipeline, depth_in_box
from water_bottle_robot.perception.views import UprightView, quarter_turns_for_up

K = Intrinsics(fx=300.0, fy=310.0, cx=200.0, cy=110.0, width=424, height=240)


def project(K, p):
    return K.fx * p[0] / p[2] + K.cx, K.fy * p[1] / p[2] + K.cy


@pytest.mark.parametrize("up, k", [((0, -1, 0), 0), ((1, 0, 0), 1), ((0, 1, 0), 2), ((-1, 0, 0), 3),
                                   ((0.3, -0.9, 0.3), 0), ((0.95, 0.1, -0.2), 1)])
def test_quarter_turns_bring_up_to_the_top(up, k):
    assert quarter_turns_for_up(up) == k
    v = UprightView.make(K, up)
    u = np.array(v.up(up))
    assert u[1] < -0.5 * np.linalg.norm(u[:2])            # points to the top of the rotated image


@pytest.mark.parametrize("k_up", [(0, -1, 0), (1, 0, 0), (0, 1, 0), (-1, 0, 0)])
def test_upright_view_is_a_consistent_camera(k_up):
    v = UprightView.make(K, k_up)
    img = np.zeros((K.height, K.width), np.uint8)
    rot = v.image(img)
    assert rot.shape == (v.K.height, v.K.width)
    rng = np.random.default_rng(0)
    for _ in range(20):
        p = np.array([rng.uniform(-0.2, 0.2), rng.uniform(-0.1, 0.1), rng.uniform(0.3, 1.0)])
        u, w = project(K, p)
        pr = v.point_from_raw(p)
        ur, wr = project(v.K, pr)
        assert v.box_to_raw((ur, wr, ur, wr))[:2] == pytest.approx((u, w), abs=1e-6)
        assert v.point_to_raw(pr) == pytest.approx(tuple(p))
    # pixels really move the way np.rot90 moves them
    img[50, 30] = 255
    r = np.argwhere(v.image(img) == 255)[0]
    assert v.box_to_raw((r[1], r[0], r[1], r[0]))[:2] == pytest.approx((30, 50))


def cylinder_box(Kv, p, r, half_h=0.05):
    """Exact box of an upright cylinder (axis along the image's y) in camera Kv."""
    x, y, z = p
    rho, ang = math.hypot(x, z), math.atan2(x, z)
    half = math.asin(r / rho)
    return (Kv.cx + Kv.fx * math.tan(ang - half), Kv.cy + Kv.fy * (y - half_h) / z,
            Kv.cx + Kv.fx * math.tan(ang + half), Kv.cy + Kv.fy * (y + half_h) / z, 0.9)


@pytest.mark.parametrize("up", [(0, -1, 0), (1, 0, 0), (-1, 0, 0)])
def test_pipeline_on_a_sideways_camera(up):
    """The head camera is on its side: the pipeline must rotate, measure, and rotate back."""
    truth = np.array([0.03, -0.02, 0.6])          # raw camera frame
    v = UprightView.make(K, up)

    def det(img):
        assert img.shape[:2] == (v.K.height, v.K.width)   # detector sees the upright image
        return [cylinder_box(v.K, v.point_from_raw(truth), 0.0235)]
    m = CameraPipeline("head", CallableDetector(det), diameter=0.047).process(np.zeros((K.height, K.width, 3), np.uint8), K, up)
    assert m.method == "width"
    assert m.point[2] == pytest.approx(truth[2], rel=0.02)
    lateral = 0 if up == (0, -1, 0) else 1                # the bottle's sideways axis in the raw image
    assert m.point[lateral] == pytest.approx(truth[lateral], abs=0.004)
    assert m.sigma[2] > m.sigma[lateral]                    # distance is the uncertain direction


def test_depth_is_used_only_when_it_agrees():
    truth = np.array([0.0, 0.0, 0.5])
    box = cylinder_box(K, truth, 0.0235)
    pipe = CameraPipeline("head", CallableDetector(lambda img: [box]), diameter=0.047)
    img = np.zeros((K.height, K.width, 3), np.uint8)
    good = np.full((K.height, K.width), truth[2] - 0.0235, np.float32)      # opaque: surface depth
    m = pipe.process(img, K, (0, -1, 0), depth=good)
    assert m.method == "width+depth" and m.point[2] == pytest.approx(0.5, rel=0.01)
    see_through = np.full((K.height, K.width), 2.0, np.float32)            # clear: sees the wall behind
    pipe.last_box = None
    m = pipe.process(img, K, (0, -1, 0), depth=see_through)
    assert m.method == "width" and m.point[2] == pytest.approx(0.5, rel=0.02)


def test_depth_in_box_ignores_holes():
    d = np.zeros((100, 100), np.float32)
    d[40:60, 40:60] = 0.8
    assert depth_in_box(d, (30, 30, 70, 70)) == pytest.approx(0.8)
    assert depth_in_box(np.zeros((100, 100)), (30, 30, 70, 70)) is None


def test_aruco_gives_the_bottle_axis():
    cv2 = pytest.importorskip("cv2")
    size, r = 0.03, 0.0235
    side_px = 40
    z = K.fx * size / side_px                                # the distance this drawn size really means
    marker = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250), 10, side_px)
    img = np.full((K.height, K.width), 255, np.uint8)
    u0, v0 = int(K.cx - side_px / 2), int(K.cy - side_px / 2)
    img[v0:v0 + side_px, u0:u0 + side_px] = marker
    Kc = Intrinsics(fx=K.fx, fy=K.fx, cx=K.cx, cy=K.cy, width=K.width, height=K.height)   # square pixels
    dets = ArucoDetector((10,), size, r).detect(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), Kc)
    assert len(dets) == 1 and dets[0].label == "aruco10"
    x, y, zz = dets[0].point
    assert zz == pytest.approx(z + r, abs=0.01)             # axis is behind the marker by the radius
    assert abs(x) < 0.01 and abs(y) < 0.01
    assert ArucoDetector((11,), size, r).detect(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), Kc) == []   # other ids ignored


def test_color_detector_finds_the_sleeve():
    cv2 = pytest.importorskip("cv2")
    img = np.zeros((240, 424, 3), np.uint8)
    img[60:180, 200:240] = (0, 200, 0)                        # green sleeve (BGR)
    d = ColorDetector((35, 85)).detect(img)
    assert d and d[0].box == pytest.approx((200, 60, 240, 180))
    assert make_detector("color:35-85").detect(np.zeros((240, 424, 3), np.uint8)) == []


def test_tracker_fuses_and_weights_by_uncertainty():
    tr = BottleTracker(TrackerConfig(q=0.01))
    truth = np.array([1.0, -0.5, 0.9])
    rng = np.random.default_rng(1)
    for i in range(40):
        t = i * 0.1
        tr.update(truth + rng.normal(0, 0.05, 3), np.eye(3) * 0.05 ** 2, t, "head")        # noisy, far
        if i > 20:
            tr.update(truth + rng.normal(0, 0.005, 3), np.eye(3) * 0.005 ** 2, t, "gripper")  # close, precise
    e = tr.estimate(4.0)
    assert np.linalg.norm(e.position - truth) < 0.01
    assert e.ok() and set(e.sources) == {"head", "gripper"}


def test_tracker_rejects_outliers_and_reacquires_a_moved_bottle():
    tr = BottleTracker(TrackerConfig(q=0.01))
    a, b = np.array([1.0, 0.0, 0.9]), np.array([1.5, 0.4, 0.9])
    R = np.eye(3) * 0.01 ** 2
    for i in range(10):
        tr.update(a, R, i * 0.1, "head")
    assert not tr.update(b, R, 1.1, "head")                       # one wild measurement: rejected
    assert np.linalg.norm(tr.estimate(1.1).position - a) < 0.01
    for i in range(4):
        tr.update(b, R, 1.2 + i * 0.1, "head")                     # it keeps saying b: the bottle moved
    assert np.linalg.norm(tr.estimate(1.6).position - b) < 0.01
    assert tr.estimate(10.0) is None                               # nothing for a long time: lost


def test_camera_to_fixed_rotates_the_covariance():
    R = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)   # optical frame looking along fixed +x
    p, C = camera_to_fixed((0, 0, 2.0), (0.01, 0.01, 0.1), R, (0.1, 0, 1.0))
    assert p == pytest.approx((2.1, 0, 1.0))
    assert C[0, 0] == pytest.approx(0.01)                       # the camera's depth error is along fixed x
