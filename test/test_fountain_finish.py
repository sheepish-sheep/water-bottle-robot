import math

import numpy as np
import pytest

from water_bottle_robot.navigation.fountain_finish import (
    FinishController, FinishParams, average_poses, blocked_ahead, blocked_turning, corrected_final,
    correction_size, detect_marker, marker_pose_2d, se2_compose, se2_inverse, wrap)


def close(a, b, tol=1e-6):
    return all(abs(wrap(u - v)) < tol if i == 2 else abs(u - v) < tol for i, (u, v) in enumerate(zip(a, b)))


def test_se2_inverse_and_compose():
    a = (1.0, -2.0, 0.7)
    assert close(se2_compose(a, se2_inverse(a)), (0, 0, 0))
    assert close(se2_compose((1, 0, math.pi / 2), (1, 0, 0)), (1, 1, math.pi / 2))


def test_correction_moves_final_rigidly_with_the_marker():
    final = (35.22, 17.15, 2.244)
    saved = (34.9, 17.7, -0.6)
    assert close(corrected_final(final, saved, saved), final)            # marker where it was: no change
    shift = (0.10, -0.05, math.radians(3))                                # AMCL off by 10 cm / 3 deg
    seen = se2_compose(shift, saved)                                      # (a shift of the whole map frame)
    got = corrected_final(final, saved, seen)
    assert close(got, se2_compose(shift, final))
    # the same error as seen near the fountain: small shift and turn around the marker itself
    seen = se2_compose(saved, (0.08, 0.03, math.radians(3)))
    got = corrected_final(final, saved, seen)
    d, a = correction_size(final, got)
    assert 0.05 < d < 0.2 and a == pytest.approx(math.radians(3))


def test_corridor_check():
    p = FinishParams()
    assert blocked_ahead(np.array([[0.5, 0.0]]), 0.5, p) == pytest.approx(0.5)     # straight ahead
    assert blocked_ahead(np.array([[0.5, 0.40]]), 0.5, p) is None                  # off to the side
    assert blocked_ahead(np.array([[-0.3, 0.0]]), 0.5, p) is None                  # behind
    assert blocked_ahead(np.array([[1.5, 0.0]]), 0.5, p) is None                   # beyond the spot
    assert blocked_ahead(np.empty((0, 2)), 0.5, p) is None
    assert blocked_turning(np.array([[0.2, 0.2]]), p) is not None
    assert blocked_turning(np.array([[0.6, 0.0]]), p) is None


def drive(ctrl, pose, points_fn, steps=3000, dt=0.05):
    """Integrate the controller's commands (unicycle) until done/blocked."""
    x, y, yaw = pose
    state = ""
    for _ in range(steps):
        v, w, state = ctrl.step((x, y, yaw), points_fn(x, y, yaw))
        if state == "done" or state.startswith("blocked"):
            break
        yaw = wrap(yaw + w * dt)
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
    return (x, y, yaw), state


def world_points(obstacles):
    """Lidar points in base_link from fixed map points."""
    obs = np.asarray(obstacles, float).reshape(-1, 2)

    def fn(x, y, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        d = obs - [x, y]
        return np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]]
    return fn


def test_reaches_the_final_pose_from_the_staging_spot():
    staging, final = (34.495, 17.835, -0.552), (35.22, 17.15, 2.244)
    walls = [(35.22 + 0.95 * math.cos(a), 17.15 + 0.95 * math.sin(a)) for a in np.linspace(-2.5, 0.3, 30)]
    (x, y, yaw), state = drive(FinishController(final), staging, world_points(walls))
    assert state == "done"
    assert math.hypot(x - final[0], y - final[1]) < 0.06
    assert abs(wrap(yaw - final[2])) < math.radians(5)


def test_stops_instead_of_steering_around_something_in_the_way():
    staging, final = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)
    (x, y, _), state = drive(FinishController(final), staging, world_points([(0.6, 0.05)]))
    assert state.startswith("blocked")
    assert x < 0.4 and abs(y) < 0.01            # it never got close and never swerved


def test_ignores_things_beside_the_corridor():
    (x, y, _), state = drive(FinishController((1.0, 0.0, 0.0)), (0.0, 0.0, 0.0),
                             world_points([(0.5, 0.45), (0.5, -0.45)]))
    assert state == "done" and abs(x - 1.0) < 0.06


def test_wont_turn_with_something_inside_the_turning_circle():
    ctrl = FinishController((0.0, 0.0, math.pi))
    v, w, state = ctrl.step((0.0, 0.0, 0.0), np.array([[0.1, 0.25]]))
    assert (v, w) == (0.0, 0.0) and state.startswith("blocked")


def test_average_poses_wraps_yaw():
    (x, y, yaw), spread = average_poses([(0, 0, math.pi - 0.01), (0.02, 0, -math.pi + 0.01)])
    assert abs(abs(yaw) - math.pi) < 1e-6 and spread == pytest.approx(0.01)


def render_marker(K, T_cam_marker, marker_id, size, shape=(720, 1280)):
    """A camera image of a flat ArUco marker at T_cam_marker (marker on a white card)."""
    cv2 = pytest.importorskip("cv2")
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    n = 400
    tag = cv2.aruco.generateImageMarker(d, marker_id, n) if hasattr(cv2.aruco, "generateImageMarker") \
        else cv2.aruco.drawMarker(d, marker_id, n)
    pad = n // 4
    card = np.full((n + 2 * pad, n + 2 * pad), 255, np.uint8)
    card[pad:pad + n, pad:pad + n] = tag
    h = size / 2.0 * (n + 2 * pad) / n          # the card's corners, marker frame (x right, y up)
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0], [0, 0, 0]], float)
    pc = (T_cam_marker[:3, :3] @ obj.T).T + T_cam_marker[:3, 3]
    uv = (np.asarray(K) @ (pc / pc[:, 2:3]).T).T[:, :2]
    src = np.float32([[0, 0], [card.shape[1], 0], [card.shape[1], card.shape[0]], [0, card.shape[0]]])
    H = cv2.getPerspectiveTransform(src, np.float32(uv[:4]))
    img = cv2.warpPerspective(card, H, (shape[1], shape[0]), borderValue=180)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def rot(axis, a):
    c, s = math.cos(a), math.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
            "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def test_detects_the_marker_pose_from_a_camera_image():
    pytest.importorskip("cv2")
    K = np.array([[910.0, 0, 640], [0, 910.0, 360], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = rot("y", math.pi) @ rot("y", math.radians(20))     # facing the camera, turned 20 deg
    T[:3, 3] = [0.10, -0.05, 1.30]
    img = render_marker(K, T, 23, 0.14)
    got = detect_marker(img, K, np.zeros(5), 23, 0.14)
    assert got is not None
    assert np.linalg.norm(got[:3, 3] - T[:3, 3]) < 0.02
    cosang = (np.trace(got[:3, :3].T @ T[:3, :3]) - 1) / 2
    assert math.degrees(math.acos(max(-1, min(1, cosang)))) < 3
    assert detect_marker(img, K, np.zeros(5), 24, 0.14) is None     # another id: not ours


def test_marker_pose_2d_is_the_direction_the_marker_faces():
    T = np.eye(4)
    T[:3, :3] = rot("z", 0.5) @ rot("y", math.pi / 2)              # marker z axis -> map +x, then turned 0.5
    T[:3, 3] = [3.0, 4.0, 0.9]
    (x, y, yaw), z = marker_pose_2d(T)
    assert (x, y, z) == (3.0, 4.0, 0.9) and yaw == pytest.approx(0.5)


def test_corridor_is_checked_toward_the_target_not_the_current_heading():
    """WVH back-out: facing 20 deg off the line to the staging spot, a wall blob straight ahead
    (but 0.5 m beside the real line) stopped it. The corridor follows the target's direction."""
    p = FinishParams()
    blob = np.array([[0.95, 0.0]])                         # straight ahead
    assert blocked_ahead(blob, 1.0, p) is not None
    assert blocked_ahead(blob, 1.0, p, heading=math.radians(30)) is None     # 0.5 m beside the line
    off = np.array([[0.8 * math.cos(0.5), 0.8 * math.sin(0.5)]])          # on the line toward +0.5 rad
    assert blocked_ahead(off, 1.0, p) is None and blocked_ahead(off, 1.0, p, heading=0.5) is not None


def test_backs_out_of_the_wvh_nook_past_the_blob():
    final, staging = (35.18, 17.17, math.radians(130)), (34.295, 17.685)
    out = math.atan2(staging[1] - final[1], staging[0] - final[0])
    (x, y, _), state = drive(FinishController((staging[0], staging[1], out)), final, world_points([(34.71, 18.02)]))
    assert state == "done" and math.hypot(x - staging[0], y - staging[1]) < 0.06


def test_stops_if_someone_steps_into_the_corridor_partway():
    """Real-world: the lane is clear when the finish starts, then a person steps in. It must stop
    short of them, not plough on (the corridor is re-checked every scan, not just at the start)."""
    final = (1.0, 0.0, 0.0)

    def points_fn(x, y, yaw):
        obstacles = [(0.75, 0.0)] if x > 0.35 else []    # someone steps in once it's underway
        return world_points(obstacles)(x, y, yaw)

    (x, y, _), state = drive(FinishController(final), (0.0, 0.0, 0.0), points_fn)
    assert state.startswith("blocked")
    assert 0.3 < x < 0.7 and abs(y) < 0.02               # made progress, then stopped short, no swerve


def test_backs_off_the_wall_if_it_ends_up_touching_one():
    """If the final pose is mistakenly saved almost on a wall, driving straight at it would jam the
    base. A blob right at the spot must read as blocked, not 'done'."""
    final = (1.0, 0.0, 0.0)
    (x, y, _), state = drive(FinishController(final), (0.0, 0.0, 0.0), world_points([(0.95, 0.0)]))
    assert state.startswith("blocked") and x < 0.9      # never drove into it


def drive_signed(ctrl, pose, points_fn, steps=3000, dt=0.05):
    """Like drive(), also recording whether it ever drove forward / backward."""
    x, y, yaw = pose
    state, fwd, back = "", False, False
    for _ in range(steps):
        v, w, state = ctrl.step((x, y, yaw), points_fn(x, y, yaw))
        if state == "done" or state.startswith("blocked"):
            break
        fwd, back = fwd or v > 1e-6, back or v < -1e-6
        yaw = wrap(yaw + w * dt)
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
    return (x, y, yaw), state, fwd, back


def test_reverses_out_of_the_nook_without_turning_round_in_it():
    """Facing into the nook (final spot), the staging spot is behind: with reverse it backs straight
    out, so the nook's side walls inside the turning circle don't stop it."""
    final, staging = (35.223, 17.149, 2.244), (34.15, 18.23)
    out = math.atan2(staging[1] - final[1], staging[0] - final[0])
    # robot facing AWAY from the staging spot, the way it parks in the nook
    start = (final[0], final[1], wrap(out + math.pi))
    side = [(start[0] + 0.3 * math.cos(start[2] + s * math.pi / 2), start[1] + 0.3 * math.sin(start[2] + s * math.pi / 2))
            for s in (1, -1)]                                   # walls 0.3 m to each side: no room to turn
    (x, y, _), state, fwd, back = drive_signed(FinishController((staging[0], staging[1], out), reverse=True),
                                               start, world_points(side))
    assert back and not fwd
    assert math.hypot(x - staging[0], y - staging[1]) < 0.06
    # without reverse it has to turn round first, and the side walls stop that
    _, state, _, _ = drive_signed(FinishController((staging[0], staging[1], out)), start, world_points(side))
    assert state.startswith("blocked")


def test_reverse_stops_for_something_behind():
    start, target = (0.0, 0.0, 0.0), (-1.0, 0.0, 0.0)
    (x, y, _), state, _, back = drive_signed(FinishController(target, reverse=True), start,
                                             world_points([(-0.6, 0.0)]))
    assert state.startswith("blocked") and "behind" in state
    assert x > -0.4 and abs(y) < 0.01


def test_reverse_still_drives_forward_to_a_target_ahead():
    (x, _, _), state, fwd, back = drive_signed(FinishController((1.0, 0.0, 0.0), reverse=True), (0.0, 0.0, 0.0),
                                               world_points([]))
    assert state == "done" and fwd and not back and abs(x - 1.0) < 0.06
