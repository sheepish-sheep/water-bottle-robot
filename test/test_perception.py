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
    pytest.importorskip("cv2")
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
    for i in range(8):
        tr.update(b, R, 1.2 + i * 0.1, "head")                     # it keeps saying b: the bottle moved
    assert np.linalg.norm(tr.estimate(2.0).position - b) < 0.01
    assert tr.estimate(10.0) is None                               # nothing for a long time: lost


def test_camera_to_fixed_rotates_the_covariance():
    R = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)   # optical frame looking along fixed +x
    p, C = camera_to_fixed((0, 0, 2.0), (0.01, 0.01, 0.1), R, (0.1, 0, 1.0))
    assert p == pytest.approx((2.1, 0, 1.0))
    assert C[0, 0] == pytest.approx(0.01)                       # the camera's depth error is along fixed x


def test_auto_labels_match_the_true_bottle_in_mujoco():
    """collect_bottle_data's boxes (from the mat's marker) vs the bottle's true pixels
    (segmentation), in the head and gripper cameras of the MuJoCo Stretch."""
    import os
    os.environ.setdefault("MUJOCO_GL", "egl")
    mujoco = pytest.importorskip("mujoco")
    from water_bottle_robot.sim.pickup_scene import PickupScene, TableSpec, build_pickup_model, place_bottle
    from water_bottle_robot.tools.collect_bottle_data import cylinder_box, marker_pose
    try:
        sc = PickupScene(look="clear,coaster", table=TableSpec(x=0.95, y=0.0, height=0.74), bottle_xy=(0.85, 0.05))
        m, info = build_pickup_model(sc)
        d = mujoco.MjData(m)
        place_bottle(m, d, sc)
        d.qpos[m.joint("joint_head_tilt").qposadr[0]] = -0.65
        mujoco.mj_forward(m, d)
        W, H = 1280, 720
        r = mujoco.Renderer(m, H, W)
    except Exception as e:
        pytest.skip(f"MuJoCo rendering unavailable: {e}")
    cam = m.camera("d435i_camera_rgb").id
    f = (H / 2) / math.tan(math.radians(m.cam_fovy[cam]) / 2)
    Kc = Intrinsics(f, f, (W - 1) / 2, (H - 1) / 2, W, H)
    r.update_scene(d, camera=cam)
    bgr = r.render()[:, :, ::-1].copy()
    r.enable_segmentation_rendering()
    r.update_scene(d, camera=cam)
    seg = r.render()
    r.close()
    pose = marker_pose(bgr, Kc, sc.coaster_id, sc.coaster_size)
    assert pose is not None
    view = UprightView.make(Kc, pose[0][:, 2])
    box = cylinder_box(*pose, Kc, (0, sc.coaster_offset), sc.bottle.radius, sc.bottle.total_height, view=view)
    mask = np.rot90(np.isin(seg[..., 0], info["bottle_geoms"]) & (seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM), view.k)
    ys, xs = np.nonzero(mask)
    true = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    ix = max(0, min(box[2], true[2]) - max(box[0], true[0])) * max(0, min(box[3], true[3]) - max(box[1], true[1]))
    iou = ix / ((box[2] - box[0]) * (box[3] - box[1]) + (true[2] - true[0]) * (true[3] - true[1]) - ix)
    assert iou > 0.75, (box, true)


def _table_points(cx, cy, sx, sy, h, step=0.02):
    xs, ys = np.meshgrid(np.arange(cx - sx / 2, cx + sx / 2, step), np.arange(cy - sy / 2, cy + sy / 2, step))
    return np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, h)], 1)


def test_grasp_pose_puts_the_bottle_on_the_arm_line():
    from water_bottle_robot.perception.occupancy import grasp_pose_for
    for a in np.radians([0, 37, 90, 200, 300]):
        x, y, yaw = grasp_pose_for((1.0, 0.5), a, 0.665)
        c, s = math.cos(yaw), math.sin(yaw)
        bx, by = c * (1.0 - x) + s * (0.5 - y), -s * (1.0 - x) + c * (0.5 - y)    # bottle in that base frame
        assert bx == pytest.approx(-0.021, abs=1e-9) and by == pytest.approx(-0.665, abs=1e-9)


def test_planner_approaches_from_the_open_side_of_the_table():
    from water_bottle_robot.perception.occupancy import LocalMap, plan_base_pose
    grid = LocalMap(center=(1.0, 0.0))
    # table 0.8 x 0.5 m centered at (1.6, 0); the bottle stands near its FAR edge (x = 1.9)
    grid.add_points(_table_points(1.6, 0.0, 0.8, 0.5, 0.74), ignore=[(1.9, 0.0)])
    pose = plan_base_pose(grid, (1.9, 0.0), (0.0, 0.0, 0.0), reach=0.665)
    assert pose is not None
    x, y, yaw = pose
    assert x > 2.0 + 0.1 or abs(y) > 0.25 + 0.15      # not on the table: behind it or off to a side
    assert grid.free_footprint(x, y, yaw)
    from water_bottle_robot.perception.occupancy import plan_base_route
    wps, final = plan_base_route(grid, (1.9, 0.0), (0.0, 0.0, 0.0), reach=0.665)
    assert final == pose
    pts = [(0.0, 0.0)] + wps + [final[:2]]
    for p, q in zip(pts, pts[1:]):                    # every leg of the route is clear
        assert grid.free_path((p[0], p[1], 0.0), q)
    # bottle on the NEAR edge: approach straight from our side, no detour
    grid2 = LocalMap(center=(1.0, 0.0))
    grid2.add_points(_table_points(1.6, 0.0, 0.8, 0.5, 0.74), ignore=[(1.3, 0.0)])
    x2, y2, _ = plan_base_pose(grid2, (1.3, 0.0), (0.0, 0.0, 0.0), reach=0.665)
    assert x2 < 1.2 and math.hypot(x2, y2) < 1.0


def test_planner_needs_room_only_for_the_turn_it_makes():
    """A long table with the bottle 25 cm in from the edge (the real robot's first runs): at
    the grasp pose there's no room for a full 360 deg turn, but the quarter turn the base
    actually makes fits. Planning used to demand the full circle and found nothing."""
    from water_bottle_robot.perception.occupancy import LocalMap, plan_base_route
    grid = LocalMap(center=(1.0, 0.0))
    grid.add_points(_table_points(1.95, 0.0, 0.8, 2.4, 0.74), ignore=[(1.80, 0.0)])   # edge at x = 1.55
    edge, bottle = 1.55, (1.80, 0.0)
    occ = grid.occupied()
    route = plan_base_route(grid, bottle, (0.0, 0.0, 0.0), reach=0.665)
    assert route is not None
    wps, (x, y, yaw) = route
    assert grid.free_footprint(x, y, yaw) and not grid.free_turn(x, y, occ=occ)   # couldn't spin all the way
    assert x < edge
    # several arm extensions, preferred first: still the preferred one when it fits
    route2 = plan_base_route(grid, bottle, (0.0, 0.0, 0.0), reach=[0.665, 0.705, 0.735])
    assert route2 is not None and route2[1] == route[1]


def test_planner_gives_up_when_boxed_in():
    from water_bottle_robot.perception.occupancy import LocalMap, plan_base_pose
    grid = LocalMap(center=(1.0, 0.0))
    for r in np.linspace(0.3, 1.2, 20):                # a ring of clutter all around the bottle
        a = np.linspace(0, 2 * math.pi, 120)
        grid.add_points(np.stack([1.5 + r * np.cos(a), r * np.sin(a), np.full(a.size, 0.5)], 1))
    assert plan_base_pose(grid, (1.5, 0.0), (0.0, 0.0, 0.0), reach=0.665) is None


def test_feature_height_shift_moves_measurements_to_the_bottles_middle():
    truth = np.array([0.0, 0.05, 0.5])            # the band's center, level camera (image down = +y)
    box = cylinder_box(K, truth, 0.0235)
    img = np.zeros((K.height, K.width, 3), np.uint8)
    plain = CameraPipeline("head", CallableDetector(lambda im: [box]), diameter=0.047)
    shifted = CameraPipeline("head", CallableDetector(lambda im: [box]), diameter=0.047, up_shift=0.10)
    a = plain.process(img, K, (0, -1, 0)).point
    b = shifted.process(img, K, (0, -1, 0)).point
    assert b[1] == pytest.approx(a[1] - 0.10, abs=1e-6)      # 10 cm UP (camera -y)
    assert b[0] == pytest.approx(a[0]) and b[2] == pytest.approx(a[2])


def test_box_from_raw_inverts_box_to_raw():
    from water_bottle_robot.perception.bottle_geometry import Intrinsics
    from water_bottle_robot.perception.views import UprightView
    K = Intrinsics(fx=900, fy=900, cx=640, cy=360, width=1280, height=720)
    img = np.zeros((720, 1280, 3), np.uint8)
    img[100:150, 300:500] = 255                                     # a box in the raw image
    for k, up in enumerate([(0, -1, 0), (1, 0, 0), (0, 1, 0), (-1, 0, 0)]):
        v = UprightView.make(K, up)
        rot = v.image(img)
        ys, xs = np.nonzero(rot[..., 0])
        expect = (xs.min(), ys.min(), xs.max(), ys.max())          # where the box landed after turning
        got = v.box_from_raw((300, 100, 499, 149))
        assert np.allclose(got, expect, atol=1), (k, got, expect)
        assert np.allclose(v.box_to_raw(got), (300, 100, 499, 149), atol=1)


def test_map_forgets_people_who_walk_away_but_keeps_tables():
    from water_bottle_robot.perception.occupancy import LocalMap
    g = LocalMap(size=4.0, center=(0.0, 0.0))
    rng = np.random.default_rng(0)
    person = np.column_stack([rng.uniform(1.0, 1.2, 200), rng.uniform(-0.1, 0.1, 200), rng.uniform(0.1, 1.7, 200)])
    table = np.column_stack([rng.uniform(-1.2, -0.6, 400), rng.uniform(-0.3, 0.3, 400), np.full(400, 0.74)])
    floor = np.column_stack([rng.uniform(-1.5, 1.5, 6000), rng.uniform(-1.5, 1.5, 6000), rng.normal(0, 0.01, 6000)])
    for _ in range(10):                                  # someone stands there for a while
        g.add_points(np.vstack([person, table, floor]))
    i, j = g.cell(1.1, 0.0)
    assert g.occupied()[i, j]
    for _ in range(8):                                   # they leave: now the floor shows there
        g.add_points(np.vstack([table, floor]))
    assert not g.occupied()[i, j], "a person who walked away is still an obstacle"
    ti, tj = g.cell(-0.9, 0.0)
    assert g.occupied()[ti, tj], "the table (floor seen under it, but its top too) must stay"
    g.clear()
    assert not g.occupied().any()


def test_stowed_gripper_passes_over_a_table_but_not_into_a_person():
    """The travel pose holds the gripper out on the arm side above HIGH_Z: a table top under it
    is fine (only the base must stay clear of the table), a person standing there is not."""
    from water_bottle_robot.perception.occupancy import LocalMap, ARM_BOX
    pose = (0.0, 0.0, 0.0)                     # arm side (-y) toward the table / person
    arm_y = (ARM_BOX[2] + ARM_BOX[3]) / 2
    table = LocalMap()
    table.add_points(_table_points(0.0, -0.75, 0.8, 0.6, 0.74))     # top at 0.74, edge at y -0.45: under the gripper
    assert table.free_footprint(*pose, margin=0.0)
    assert not table.occupied_high().any()
    person = LocalMap()
    pts = np.array([[x, y, z] for x in (-0.03, 0.0, 0.03) for y in (arm_y - 0.02, arm_y, arm_y + 0.02)
                    for z in np.arange(0.1, 1.6, 0.05)])
    person.add_points(pts)
    assert person.occupied_high().any() and not person.free_footprint(*pose, margin=0.0)
    # turning in place sweeps the gripper's circle: blocked by the person, not by the table top
    assert table.free_turn(0.0, 0.0) and not person.free_turn(0.0, 0.0)
    # the high layer survives the trip through the two ROS topics
    pytest.importorskip("nav_msgs")
    from water_bottle_robot.perception.occupancy import map_from_msg, map_to_msg
    g = map_from_msg(map_to_msg(person, "odom"), map_to_msg(person, "odom", high=True))
    assert not g.free_footprint(*pose, margin=0.0)
    g2 = map_from_msg(map_to_msg(table, "odom"), map_to_msg(table, "odom", high=True))
    assert g2.free_footprint(*pose, margin=0.0)


def _scene_with_band_and_blob():
    """A level camera: the bottle's 4.7 x 6 cm green band 1 m ahead, and a much bigger green
    patch (a chair, a poster) 1.5 m away. Returns image, depth and the band's center column."""
    img = np.zeros((K.height, K.width, 3), np.uint8)
    depth = np.full((K.height, K.width), 3.0, np.float32)
    bw, bh = int(round(K.fx * 0.047 / 1.0)), int(round(K.fy * 0.06 / 1.0))
    u0, v0 = 300, 100
    img[v0:v0 + bh, u0:u0 + bw] = (0, 200, 0)
    depth[v0:v0 + bh, u0:u0 + bw] = 1.0 - 0.0235
    img[60:180, 40:160] = (0, 200, 0)                    # the big green thing, tried first (bigger)
    depth[60:180, 40:160] = 1.5
    return img, depth, u0 + bw / 2


def test_a_bigger_green_thing_in_view_doesnt_hide_the_bottle():
    # robot 3061: the pipeline took one detection per frame (the biggest, or the one it was
    # tracking); when that one failed, the bottle in the same frame was never measured
    img, depth, uc = _scene_with_band_and_blob()
    m = CameraPipeline("head", ColorDetector(), diameter=0.047).process(img, K, (0, -1, 0), depth=depth)
    assert m is not None and m.point[2] == pytest.approx(1.0, rel=0.05)
    assert m.point[0] == pytest.approx((uc - K.cx) / K.fx * m.point[2], abs=0.02)


def test_the_next_candidate_is_tried_when_the_caller_rejects_one():
    img, depth, uc = _scene_with_band_and_blob()
    pipe = CameraPipeline("head", ColorDetector(), diameter=0.047)
    tried = []

    def accept(meas):                                    # e.g. the localizer: "that's on the robot"
        tried.append(meas.point[2])
        return len(tried) > 1
    m = pipe.process(img, K, (0, -1, 0), accept=accept)  # no depth: the blob makes a measurement
    # width only (a 14 px band): ~7% from rounding
    assert len(tried) == 2 and m is not None and m.point[2] == pytest.approx(1.0, rel=0.1)
