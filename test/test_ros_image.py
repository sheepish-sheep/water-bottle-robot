"""The numpy image bridge gives the same arrays as cv_bridge (where cv_bridge works)."""
import numpy as np
import pytest

pytest.importorskip("sensor_msgs.msg")
from water_bottle_robot.perception.ros_image import ImageBridge  # noqa: E402


def _cases():
    rng = np.random.default_rng(0)
    return [("bgr8", rng.integers(0, 255, (5, 7, 3), dtype=np.uint8)),
            ("rgb8", rng.integers(0, 255, (5, 7, 3), dtype=np.uint8)),
            ("16UC1", rng.integers(0, 4000, (5, 7), dtype=np.uint16)),
            ("32FC1", rng.random((5, 7)).astype(np.float32))]


@pytest.mark.parametrize("enc,a", _cases())
def test_round_trip_and_bgr(enc, a):
    b = ImageBridge()
    m = b.cv2_to_imgmsg(a, enc)
    assert m.encoding == enc and m.step == a.strides[0]
    assert np.array_equal(b.imgmsg_to_cv2(m), a)
    if enc == "rgb8":
        assert np.array_equal(b.imgmsg_to_cv2(m, "bgr8"), a[:, :, ::-1])


def test_row_padding_is_dropped():
    a = np.arange(5 * 7 * 3, dtype=np.uint8).reshape(5, 7, 3)
    m = ImageBridge().cv2_to_imgmsg(a, "bgr8")
    m.step = 7 * 3 + 3
    m.data = b"".join(bytes(r.tobytes()) + b"\0\0\0" for r in a)
    assert np.array_equal(ImageBridge().imgmsg_to_cv2(m, "bgr8"), a)


def test_matches_cv_bridge():
    cvb = pytest.importorskip("cv_bridge").CvBridge()
    for enc, a in _cases():
        try:
            m = cvb.cv2_to_imgmsg(a, enc)
        except Exception:
            pytest.skip("cv_bridge itself is broken here (newer OpenCV)")
        assert np.array_equal(ImageBridge().imgmsg_to_cv2(m), cvb.imgmsg_to_cv2(m))
        if enc in ("bgr8", "rgb8"):
            assert np.array_equal(ImageBridge().imgmsg_to_cv2(m, "bgr8"), cvb.imgmsg_to_cv2(m, "bgr8"))


def test_building_a_full_frame_is_fast():
    import time
    a = np.zeros((720, 1280, 3), np.uint8)
    ImageBridge().cv2_to_imgmsg(a, "bgr8")
    t = time.perf_counter()
    for _ in range(5):
        ImageBridge().cv2_to_imgmsg(a, "bgr8")
    assert (time.perf_counter() - t) / 5 < 0.02        # was 0.13 s with bytes (byte-by-byte check)
