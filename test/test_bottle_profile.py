"""The bottle file: parsing, the specs it makes, its sanity checks, and that the default
file describes the bottle the sim validated."""
import os

import pytest

from water_bottle_robot import bottle_profile as bp
from water_bottle_robot.perception.detection import make_detector

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, "..", "config", "bottle.yaml")


def test_default_file_loads_and_is_sane():
    p = bp.load(DEFAULT)
    assert p.problems() == []
    params = p.localizer_params()
    assert params["head.detector"].startswith("color:") and params["gripper.detector"].startswith("aruco:")
    for cam in ("head", "gripper", "head_markers"):
        make_detector(params[f"{cam}.detector"], p.radius)       # the specs parse
    # the head tracks the band, so it also reads the markers (confirmation up close)
    assert params["head_markers.detector"] == params["gripper.detector"]
    assert params["head_markers.feature_height"] == params["gripper.feature_height"]


def test_default_file_matches_the_sim_bottle():
    pytest.importorskip("mujoco")
    from water_bottle_robot.sim.pickup_scene import PickupScene, band_center, taped_detector_spec
    from water_bottle_robot.sim.pickup_sim import _feature_shift
    p = bp.load(DEFAULT)
    sc = PickupScene(look="clear,taped,sleeve")
    assert p.diameter == pytest.approx(2 * sc.bottle.radius)
    assert p.height == pytest.approx(sc.bottle.total_height)
    assert p.body_height == pytest.approx(sc.bottle.body_height)
    assert p.band.center == pytest.approx(band_center(sc), abs=1e-3)
    assert p.markers.size == pytest.approx(sc.taped_size) and len(p.markers.ids) == sc.taped_n
    assert p.detector("gripper") == taped_detector_spec(sc)
    mid = sc.bottle.total_height / 2       # the sim's shift = mid - feature height: the same as the localizer's
    assert mid - p.feature_height("gripper") == pytest.approx(_feature_shift("taped", sc), abs=1e-3)
    assert mid - p.feature_height("head") == pytest.approx(_feature_shift("color:35-85", sc), abs=1e-3)


def test_problems_are_reported():
    p = bp.from_dict({"diameter": 0.047, "height": 0.27, "band": {"bottom": 0.09, "top": 0.15},
                      "markers": {"ids": list(range(10, 18)), "size": 0.03}})
    probs = " ".join(p.problems())
    assert "under the fingers" in probs            # the band
    assert "circumference" in probs                # 8 x 3.6 cm don't fit around 15 cm
    assert "too curved" in probs                   # 3 cm on a 2.35 cm radius
    with pytest.raises(ValueError):
        bp.from_dict({"diamter": 0.05})            # typo: refused, not ignored


def test_yolo_and_no_band():
    p = bp.from_dict({"head": "yolo", "gripper": "yolo", "band": None, "markers": None, "yolo": "m_openvino@320"})
    assert p.detector("head") == "yolo:m_openvino@320" and p.feature_height("head") == -1.0
    assert p.problems() == []
    p = bp.from_dict({"head": "band", "band": None})
    assert any("no 'band' section" in s for s in p.problems())


def test_sheet_and_side_view(tmp_path):
    p = bp.load(DEFAULT)
    assert os.path.getsize(bp.marker_sheet(p, str(tmp_path / "m.pdf"))) > 1000
    assert os.path.getsize(bp.side_view(p, str(tmp_path / "s.png"))) > 1000


def test_bottle_watch_format():
    from water_bottle_robot.tools.bottle_watch import fmt
    s = {"frame": "odom", "seen": True, "position": [1.2, -0.3, 0.85], "age": 0.1,
         "cov": [[0.0004, 0, 0], [0, 0.0001, 0], [0, 0, 0.0001]], "sources": {"head": 0.1},
         "cameras": {"head": {"fps": 15.0}, "gripper": {"fps": 10.0}}}
    line = fmt(s, (0.92, -0.31, 0.85))
    assert "0.92 m ahead 0.31 m right" in line and "+-2.0 cm" in line and "head 15fps" in line
    assert fmt({"seen": False, "frame": "odom", "cameras": {}}).startswith("not seen")


def test_band_brightness_reaches_the_detector():
    p = bp.from_dict({"diameter": 0.076, "height": 0.26, "band": {"min_saturation": 80, "min_value": 30}})
    spec = p.detector("head")
    assert spec.endswith("@80,30")
    det = make_detector(spec)
    assert (det.min_sat, det.min_val) == (80, 30)
    assert make_detector("color:35-85@100").min_val == 60                    # old specs unchanged
    assert bp.load("bottle.yaml").detector("head").count(",") == 0
