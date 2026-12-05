"""ROS plumbing for the two-camera pickup, without a robot or sim:

- bottle_localizer: a camera image (a green sleeve, color detector) + camera_info + TF in,
  /bottle/state out, at the right place in odom.
- RosPickupRobot: base turns go to the driver as rotate_mobile_base goals; the localizer's
  odom estimate comes back in base_link through TF; the head is pointed from TF.

    python3 -m pytest test/test_pickup_ros.py -q      # needs ROS + ~/ament_ws sourced
"""
import json
import math
import time
import types

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
tf2_ros = pytest.importorskip("tf2_ros")
from geometry_msgs.msg import TransformStamped  # noqa: E402

OPTICAL = (-0.5, 0.5, -0.5, 0.5)     # base_link -> a level camera looking along +x (optical frame)


def tf_msg(parent, child, xyz, q=(0, 0, 0, 1)):
    t = TransformStamped()
    t.header.frame_id, t.child_frame_id = parent, child
    t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = (float(v) for v in xyz)
    t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = \
        (float(v) for v in q)
    return t


@pytest.fixture
def ros():
    rclpy.init()
    yield
    rclpy.try_shutdown()


def _run_localizer(cam_x=0.2, wait=15.0, tag="t"):
    """A synthetic green sleeve 0.6 m ahead of a level head camera at base x = cam_x; returns
    the /bottle/state messages."""
    import threading
    from water_bottle_robot.perception.ros_image import ImageBridge as CvBridge
    from rclpy.executors import MultiThreadedExecutor
    from sensor_msgs.msg import CameraInfo, Image
    from std_msgs.msg import String
    from water_bottle_robot.perception import bottle_localizer as bl

    # a 4.7 cm green sleeve 0.6 m ahead of a level camera that sits 1 m up, 0.2 m ahead of base_link;
    # base_link is at (2, 1) in odom, turned 90 deg left
    W, H, f, z, D = 424, 240, 300.0, 0.6, 0.047
    half = f * math.tan(math.asin((D / 2) / z))
    img = np.zeros((H, W, 3), np.uint8)
    img[80:160, int(W / 2 - half):int(W / 2 + half)] = (0, 200, 0)

    def run_node():
        argv = ["bottle_localizer", "--ros-args", "-p", "head.detector:=color:35-85", "-p", "gripper.enabled:=false",
                "-p", f"diameter:={D}", "-p", f"head.image_topic:=/{tag}/image", "-p", f"head.info_topic:=/{tag}/info",
                "-p", "head.depth_topic:=''", "-r", f"/bottle/state:=/{tag}/state", "-r", f"__node:=loc_{tag}"]
        bl.main(argv)
    # bl.main calls rclpy.init itself: give it its own context by shutting down ours first (an
    # earlier run's localizer may have shut it down already)
    try:
        rclpy.shutdown()
    except RuntimeError:
        pass
    th = threading.Thread(target=run_node, daemon=True)
    th.start()
    time.sleep(2.0)
    ctx = rclpy.context.Context()
    rclpy.init(context=ctx)
    helper = rclpy.create_node("helper", context=ctx)
    states = []
    helper.create_subscription(String, f"/{tag}/state", lambda m: states.append(json.loads(m.data)), 10)
    pub_img = helper.create_publisher(Image, f"/{tag}/image", 10)
    pub_info = helper.create_publisher(CameraInfo, f"/{tag}/info", 10)
    stat = tf2_ros.StaticTransformBroadcaster(helper)
    s2 = math.sqrt(0.5)
    stat.sendTransform([tf_msg("odom", "base_link", (2.0, 1.0, 0.0), (0, 0, s2, s2)),
                        tf_msg("base_link", "cam_optical", (cam_x, 0.0, 1.0), OPTICAL)])
    info = CameraInfo(width=W, height=H)
    info.header.frame_id = "cam_optical"
    info.k = [f, 0.0, (W - 1) / 2, 0.0, f, (H - 1) / 2, 0.0, 0.0, 1.0]
    msg = CvBridge().cv2_to_imgmsg(img, "bgr8")
    msg.header.frame_id = "cam_optical"
    ex = MultiThreadedExecutor(context=ctx)
    ex.add_node(helper)
    t0 = time.time()
    while time.time() - t0 < wait and not any(s.get("seen") for s in states) or (not states and time.time() - t0 < 20.0):
        pub_info.publish(info)
        pub_img.publish(msg)
        ex.spin_once(timeout_sec=0.05)
    helper.destroy_node()
    rclpy.shutdown(context=ctx)
    return states


def test_localizer_publishes_the_bottle_in_odom(ros):
    states = _run_localizer()
    seen = [s for s in states if s.get("seen")]
    assert seen, states[-1:] if states else "no /bottle/state"
    s = seen[-1]
    assert s["frame"] == "odom" and "head" in s["sources"]
    # camera at odom (2, 1.2, 1) looking along odom +y (base turned 90 deg): the bottle 0.6 m further along +y
    assert s["position"][0] == pytest.approx(2.0, abs=0.02)
    assert s["position"][1] == pytest.approx(1.2 + 0.6, abs=0.04)
    assert s["cameras"]["head"]["fps"] >= 0


def test_localizer_ignores_detections_on_the_robot_itself(ros):
    # the same green sleeve, but 0.6 m ahead of a camera 0.6 m behind base_link: inside the base
    # footprint (on robot 3061 the head, looking down, found green-ish bits of the robot)
    states = _run_localizer(cam_x=-0.6, wait=5.0, tag="onrobot")
    assert states and not any(s.get("seen") for s in states)


def test_ros_pickup_robot_turns_reads_and_looks(ros, monkeypatch):
    pytest.importorskip("hello_helpers.gripper_conversion")
    import sys
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from test_handoff_ros import FakeNode
    from water_bottle_robot.manipulation import pickup_ros

    node = FakeNode()
    node.pos.update({"joint_head_pan": 0.0, "joint_head_tilt": 0.0})
    node.NAMES = FakeNode.NAMES + ["joint_head_pan", "joint_head_tilt"]
    buf = tf2_ros.Buffer()
    s2 = math.sqrt(0.5)
    zero = rclpy.time.Time().to_msg()
    for t in (tf_msg("odom", "base_link", (2.0, 1.0, 0.0), (0, 0, s2, s2)),
              tf_msg("base_link", "link_head_pan", (0.0, 0.0, 1.3)),
              tf_msg("base_link", "link_head_tilt", (0.0, 0.0, 1.35))):
        t.header.stamp = zero
        buf.set_transform_static(t, "test")
    node.tf2_buffer = buf
    rr = pickup_ros.RosPickupRobot(node)

    rr.turn_base(math.radians(30), 0.3)
    assert node.goals[-1] == {"rotate_mobile_base": (pytest.approx(math.radians(30)), 0.3)}
    assert rr.base_future is not None
    assert rr.base_pose() == pytest.approx((2.0, 1.0, math.pi / 2))

    # the localizer says the bottle is at odom (2, 2, 0.9): 1 m ahead of the base (it faces +y)
    rr.on_state(types.SimpleNamespace(data=json.dumps(
        {"frame": "odom", "seen": True, "position": [2.0, 2.0, 0.9], "cov": np.eye(3).tolist(), "age": 0.1,
         "sources": {"head": 0.1}, "n": 5, "generation": 2})))
    v = rr.bottle()
    assert v.position == pytest.approx((1.0, 0.0, 0.9), abs=1e-6)
    assert v.generation == 2 and v.seen_by("head")

    rr.look_at(v.position)                                           # sent at once, no flush needed
    g = node.goals[-1]
    assert g["joint_head_pan"][0] == pytest.approx(0.0, abs=1e-6)                       # straight ahead
    assert g["joint_head_tilt"][0] == pytest.approx(math.atan2(0.9 - 1.35, 1.0), abs=1e-6)   # looking down

    t = time.time()
    monkeypatch.setattr(pickup_ros.time, "time", lambda: t + 5.0)
    assert rr.bottle() is None                                       # stale localizer output: not seen


def test_base_moves_are_tracked_on_odom_not_the_drivers_early_ok(ros, monkeypatch):
    """stretch_driver reports a base goal done as soon as it's commanded; the robot must wait
    until odom shows it moved the distance AND stopped."""
    pytest.importorskip("hello_helpers.gripper_conversion")
    import sys
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from test_handoff_ros import FakeNode
    from water_bottle_robot.manipulation import handoff_ros, pickup_ros

    clock = [100.0]
    monkeypatch.setattr(handoff_ros.time, "time", lambda: clock[0])
    node = FakeNode()
    buf = tf2_ros.Buffer()
    node.tf2_buffer = buf

    def odom(x, yaw=0.0):
        t = tf_msg("odom", "base_link", (x, 0.0, 0.0), (0, 0, math.sin(yaw / 2), math.cos(yaw / 2)))
        t.header.stamp = rclpy.time.Time().to_msg()
        buf.set_transform_static(t, "test")

    odom(0.0)
    rr = pickup_ros.RosPickupRobot(node)
    rr.translate_base(0.20, 0.05)
    assert not rr.motion_done()                      # the driver already said OK; odom hasn't moved
    for x in (0.05, 0.12, 0.19, 0.2):
        clock[0] += 0.3
        odom(x)
        assert not rr.motion_done()                  # still moving
    clock[0] += 0.3
    assert rr.motion_done()                          # there and stopped

    rr.turn_base(math.radians(90), 0.3)
    clock[0] += 0.3
    assert not rr.motion_done()
    odom(0.2, math.radians(89.5))
    clock[0] += 0.3
    rr.motion_done()
    clock[0] += 0.3
    assert rr.motion_done()


def test_obstacle_map_survives_the_ros_message():
    pytest.importorskip("nav_msgs")
    from water_bottle_robot.perception.occupancy import LocalMap, map_from_msg, map_to_msg
    g = LocalMap(size=4.0, center=(1.0, -0.5))
    g.add_points(np.array([[1.6, 0.2, 0.7]] * 3 + [[0.4, -1.1, 0.3]] * 3))
    back = map_from_msg(map_to_msg(g, "odom"))
    assert (back.occupied() == g.occupied()).all()
    assert back.free_footprint(0.0, 0.0, 0.0) and not back.free_footprint(1.6, 0.2, 0.0)


def test_velocity_drive_uses_navigation_mode_and_always_switches_back(ros, monkeypatch):
    """drive_velocity: navigation mode once, a Twist per call on /stretch/cmd_vel; stop_base: zero
    twist + position mode. Stale odom stops it. halt() stops a velocity drive too."""
    pytest.importorskip("hello_helpers.gripper_conversion")
    import sys
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from test_handoff_ros import FakeNode
    from water_bottle_robot.manipulation import pickup_ros
    from water_bottle_robot.manipulation.handoff_real import Abort

    node = FakeNode()
    real = rclpy.create_node("vel_test")
    node.get_clock = real.get_clock
    calls, sent = [], []

    def service(mode):
        def call_async(req):
            calls.append(mode)
            return types.SimpleNamespace(done=lambda: True, result=lambda: types.SimpleNamespace(success=True))
        return types.SimpleNamespace(call_async=call_async)
    node.switch_to_navigation_mode_service = service("navigation")
    node.switch_to_position_mode_service = service("position")
    node.create_publisher = lambda typ, topic, depth: types.SimpleNamespace(
        publish=lambda m: sent.append((topic, m.linear.x, m.angular.z)))

    def odom(age=0.0):
        t = tf_msg("odom", "base_link", (0.0, 0.0, 0.0))
        now = real.get_clock().now().nanoseconds * 1e-9 - age
        t.header.stamp.sec, t.header.stamp.nanosec = int(now), int((now % 1) * 1e9)
        node.tf2_buffer = tf2_ros.Buffer()                 # only this transform (the latest wins otherwise)
        node.tf2_buffer.set_transform(t, "test")

    odom()
    rr = pickup_ros.RosPickupRobot(node)
    rr.drive_velocity(0.1, 0.2)
    rr.drive_velocity(0.1, 0.3)
    assert calls == ["navigation"] and sent[-1] == ("/stretch/cmd_vel", 0.1, 0.3)
    rr.stop_base()
    assert calls == ["navigation", "position"] and sent[-1][1:] == (0.0, 0.0)
    rr.stop_base()                                         # twice is fine: no second mode switch
    assert calls == ["navigation", "position"]

    odom(age=1.0)                                          # odom stopped updating
    with pytest.raises(Abort):
        rr.drive_velocity(0.1, 0.0)
    assert calls[-1] == "position" and sent[-1][1:] == (0.0, 0.0)

    odom()
    rr.drive_velocity(0.05, 0.0)
    rr.halt()
    assert calls[-1] == "position" and sent[-1][1:] == (0.0, 0.0) and node.stopped == 1
    real.destroy_node()


class StubNav:
    """Stands in for Nav2Client: finishes with `result` after `ticks` status polls."""
    def __init__(self, result="succeeded", ticks=3):
        self.result, self.ticks, self.started, self.cancels = result, ticks, [], 0
        self.client = types.SimpleNamespace(server_is_ready=lambda: True)

    def start(self, x, y, yaw):
        self.started.append((x, y, yaw))
        self.n = 0

    def status(self):
        self.n += 1
        return self.result if self.n > self.ticks else "active"

    def reason(self):
        return "" if self.result == "succeeded" else f"Nav2 {self.result} the goal"

    def cancel(self):
        self.cancels += 1


def test_navigate_to_uses_navigation_mode_and_always_cancels_and_switches_back(ros, monkeypatch):
    pytest.importorskip("hello_helpers.gripper_conversion")
    import sys
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from test_handoff_ros import FakeNode
    from water_bottle_robot.manipulation import pickup_ros

    node = FakeNode()
    real = rclpy.create_node("nav_test")
    node.get_clock = real.get_clock
    calls = []

    def service(mode):
        def call_async(req):
            calls.append(mode)
            return types.SimpleNamespace(done=lambda: True, result=lambda: types.SimpleNamespace(success=True))
        return types.SimpleNamespace(call_async=call_async)
    node.switch_to_navigation_mode_service = service("navigation")
    node.switch_to_position_mode_service = service("position")
    twists = []
    node.create_publisher = lambda typ, topic, depth: types.SimpleNamespace(
        publish=lambda m: twists.append((topic, m.linear.x, m.angular.z)))

    def odom(x=0.0, y=0.0, yaw=0.0):
        t = tf_msg("odom", "base_link", (x, y, 0.0), (0, 0, math.sin(yaw / 2), math.cos(yaw / 2)))
        now = real.get_clock().now().nanoseconds * 1e-9
        t.header.stamp.sec, t.header.stamp.nanosec = int(now), int((now % 1) * 1e9)
        node.tf2_buffer = tf2_ros.Buffer()
        node.tf2_buffer.set_transform(t, "test")

    def drain(gen):
        try:
            while True:
                next(gen)
                odom(1.0, 0.5)
        except StopIteration as e:
            return e.value

    rr = pickup_ros.RosPickupRobot(node)
    assert not rr.navigates                                # no Nav2 client yet
    rr.nav = StubNav()
    assert rr.navigates
    odom()
    ok, why = drain(rr.navigate_to(1.0, 0.5, 0.0))
    assert ok, why
    assert rr.nav.started == [(1.0, 0.5, 0.0)] and calls == ["navigation", "position"] and rr.nav.cancels == 1

    rr.nav = StubNav("aborted")
    ok, why = drain(rr.navigate_to(1.0, 0.5, 0.0))
    assert not ok and "aborted" in why and calls[-1] == "position"

    # closed early (the task loop was stopped: Abort / Ctrl-C): goal cancelled, back to position mode
    rr.nav = StubNav(ticks=100)
    g = rr.navigate_to(1.0, 0.5, 0.0)
    next(g)
    assert calls[-1] == "navigation"
    g.close()
    assert rr.nav.cancels == 1 and calls[-1] == "position"

    # arrived per Nav2 but far from the goal: not ok
    rr.nav = StubNav()
    odom()
    ok, why = drain(rr.navigate_to(3.0, 0.5, 0.0))
    assert not ok and "off" in why

    # Nav2 arrives at some heading (local_nav doesn't enforce it): navigate_to turns in place by velocity
    rr.nav = StubNav()
    odom(1.0, 0.5)
    g, yaw = rr.navigate_to(1.0, 0.5, 1.0), [0.0]
    try:
        while True:
            next(g)
            if twists and twists[-1][2] > 0:
                yaw[0] = min(1.0, yaw[0] + 0.05)      # the base turns while told to
            odom(1.0, 0.5, yaw[0])
    except StopIteration as e:
        ok, why = e.value
    assert ok, why
    assert any(t[0] == "/stretch/cmd_vel" and t[1] == 0.0 and t[2] > 0 for t in twists)
    assert calls[-1] == "position" and twists[-1][1:] == (0.0, 0.0)

    rr.halt()
    assert rr.nav.cancels >= 2
    real.destroy_node()


def test_nav2_client_sends_cancels_and_times_out(ros):
    """Nav2Client against a real NavigateToPose action server (in-process)."""
    import threading
    from nav2_msgs.action import NavigateToPose
    from rclpy.action import ActionServer, CancelResponse, GoalResponse
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    from water_bottle_robot.navigation.nav2_client import Nav2Client

    srv_node, cli_node = rclpy.create_node("fake_nav2"), rclpy.create_node("nav_client")
    seen = {"goals": [], "canceled": 0}
    mode = {"finish": True}

    def execute(handle):
        seen["goals"].append(handle.request.pose)
        t0 = time.time()
        while time.time() - t0 < (0.3 if mode["finish"] else 30.0):
            if handle.is_cancel_requested:
                seen["canceled"] += 1
                handle.canceled()
                return NavigateToPose.Result()
            time.sleep(0.02)
        handle.succeed()
        return NavigateToPose.Result()

    ActionServer(srv_node, NavigateToPose, "/local_nav/navigate_to_pose", execute_callback=execute,
                 goal_callback=lambda g: GoalResponse.ACCEPT, cancel_callback=lambda g: CancelResponse.ACCEPT,
                 callback_group=ReentrantCallbackGroup())
    ex = MultiThreadedExecutor()
    ex.add_node(srv_node)
    ex.add_node(cli_node)
    th = threading.Thread(target=ex.spin, daemon=True)
    th.start()
    try:
        nav = Nav2Client(cli_node)
        assert nav.wait_ready(5.0)
        ok, why = nav.go(1.0, 2.0, math.pi / 2, timeout=10.0)
        assert ok, why
        p = seen["goals"][-1]
        assert p.header.frame_id == "odom" and (p.pose.position.x, p.pose.position.y) == (1.0, 2.0)
        assert p.pose.orientation.z == pytest.approx(math.sqrt(0.5))

        mode["finish"] = False
        ok, why = nav.go(1.0, 2.0, 0.0, timeout=0.5)        # never arrives: cancelled on the timeout
        assert not ok and "didn't arrive" in why
        t0 = time.time()
        while seen["canceled"] < 1 and time.time() - t0 < 5.0:
            time.sleep(0.05)
        assert seen["canceled"] == 1

        nav.start(0.0, 0.0, 0.0)                              # cancel right after sending
        nav.cancel()
        t0 = time.time()
        while seen["canceled"] < 2 and time.time() - t0 < 5.0:
            time.sleep(0.05)
        assert seen["canceled"] == 2 and nav.status() == "canceled"

        bad = Nav2Client(cli_node, "/nobody/navigate_to_pose")
        bad.start(0.0, 0.0, 0.0)
        assert bad.status() == "failed" and "no Nav2" in bad.reason()
    finally:
        ex.shutdown()
        srv_node.destroy_node()
        cli_node.destroy_node()


def test_scan_points_are_the_lidar_scan_in_odom():
    import time as _t
    import types as _ty
    from sensor_msgs.msg import LaserScan
    from water_bottle_robot.manipulation.pickup_ros import RosPickupRobot
    r = RosPickupRobot.__new__(RosPickupRobot)
    m = LaserScan()
    m.header.frame_id = "laser"
    m.angle_min, m.angle_increment = 0.0, math.pi / 2
    m.range_min, m.range_max = 0.15, 12.0
    m.ranges = [1.0, 0.5, float("inf"), 0.01]            # ahead, left, no return, too close
    r._scan = (_t.time(), m)
    # the laser at (2, 1) in odom, turned +90 deg
    q = _ty.SimpleNamespace(x=0.0, y=0.0, z=math.sin(math.pi / 4), w=math.cos(math.pi / 4))
    tr = _ty.SimpleNamespace(x=2.0, y=1.0, z=0.2)
    r._tf = lambda target, source: _ty.SimpleNamespace(transform=_ty.SimpleNamespace(rotation=q, translation=tr))
    p = r.scan_points()
    assert p.shape == (2, 2)
    assert p[0] == pytest.approx([2.0, 2.0], abs=1e-6)    # 1 m "ahead" of a laser facing +y
    assert p[1] == pytest.approx([1.5, 1.0], abs=1e-6)    # 0.5 m to its left = -x
    r._scan = (_t.time() - 2.0, m)
    assert r.scan_points() is None                         # stale: not used
