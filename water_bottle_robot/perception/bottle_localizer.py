"""
ROS 2 node: find the bottle with BOTH cameras (head D435i + gripper D405) and
publish one fused estimate in a fixed frame.

    ros2 run water_bottle_robot bottle_localizer                       # defaults: real robot topics, YOLO
    ros2 run water_bottle_robot bottle_localizer --ros-args \\
        -p head.detector:=aruco:10@0.05 -p gripper.detector:=aruco:10@0.05 -p diameter:=0.047
    ros2 run water_bottle_robot bottle_localizer --ros-args -p sim:=true   # stretch_simulation topic names

Each camera runs in its own worker thread on the NEWEST frame only (a slow detector
never queues up old images or blocks the other camera):
    frame -> upright view (TF "up") -> detector -> 3D measurement + uncertainty (measure.py)
          -> TF into the fixed frame -> BottleTracker (localizer.py, shared, locked)

Publishes
  /bottle/state            std_msgs/String (JSON): position + covariance in fixed_frame, age, which
                           cameras see it, detector fps/ms per camera. What pickup_ros reads.
  /bottle/estimate         geometry_msgs/PoseWithCovarianceStamped (for RViz)
  /bottle/debug/head       sensor_msgs/Image, annotated (and /bottle/debug/gripper), if debug_images
  /bottle/obstacles_high   the same, only obstacles reaching above occupancy.HIGH_Z (0.8 m: what the stowed
                           gripper, out to the side above table height, could hit)
  /bottle/obstacles        nav_msgs/OccupancyGrid: what the head depth sees around (tables, people), minus
                           the robot itself and the bottle. pickup_ros plans the base route on it.
Service
  /bottle/reset            std_srvs/Trigger: forget the bottle
  /bottle/clear_map        std_srvs/Trigger: start the obstacle map over (pickup_ros: before each survey)
  /bottle/gripper_empty    std_srvs/SetBool: while true, the head ignores detections at the robot's own
                           gripper (link_grasp_center): the stowed gripper sits on the arm's line, right
                           where the head looks for a bottle beside the table, and on robot 3061 the head
                           took it for the bottle and never measured the real one behind it. Off by
                           default; pickup_ros turns it on while the gripper is empty.

Parameters (per camera: head.*, gripper.* and head_markers.*; head_markers reads the HEAD's image for the
bottle's ArUco markers, on only when head_markers.detector is set: the bottle file sets it when the
head tracks the band and the bottle has markers)
  <cam>.enabled            true
  <cam>.image_topic        /camera/color/image_raw | /gripper_camera/color/image_rect_raw
  <cam>.info_topic         /camera/color/camera_info | /gripper_camera/color/camera_info
  <cam>.depth_topic        /camera/aligned_depth_to_color/image_raw | "" (no depth)
  <cam>.detector           detector spec (perception/detection.py), default "yolo:yolo11n.pt@320";
                           use an exported OpenVINO model on the robot (export_detector)
  <cam>.max_rate           Hz cap for the detector on this camera (30: above both cameras' rates, so
                           each runs on every frame; a worker only runs on a NEW frame). Lower it if
                           a slow detector (YOLO without OpenVINO) eats the CPU.
  bottle_file              config/bottle.yaml (or a path): sets diameter, bottle_height and each camera's
                           detector and feature_height from one file (bottle_profile.py). Any of those
                           given with -p still win.
  image_reliable           true (false with sim:=true): RELIABLE image subscriptions. Best-effort loses
                           most 1280x720 frames on the robot (15 Hz published, ~4 Hz received).
  diameter                 m, the bottle's (width-based distance depends on it)
  fixed_frame              odom (falls back to base_link if odom isn't in TF)
  height_range             [0.05, 1.80] m above the floor (odom/base_link z): detections outside are
                           dropped (a sliver of something green far off can project below the floor)
  q                        m/sqrt(s), how fast the bottle may wander (person-held ~0.05, table ~0.01)
"""
import json
import math
import threading
import time

import numpy as np

from water_bottle_robot.perception.bottle_geometry import Intrinsics
from water_bottle_robot.perception.localizer import BottleTracker, TrackerConfig, camera_to_fixed
from water_bottle_robot.perception.measure import CameraPipeline
from water_bottle_robot.perception.occupancy import FOOTPRINT

DEFAULTS = {
    "head": dict(image_topic="/camera/color/image_raw", info_topic="/camera/color/camera_info",
                 depth_topic="/camera/aligned_depth_to_color/image_raw", max_rate=30.0),
    "gripper": dict(image_topic="/gripper_camera/color/image_rect_raw", info_topic="/gripper_camera/color/camera_info",
                    depth_topic="", max_rate=30.0),
    # the head's image again, read for the bottle's ArUco markers (confirms a band sighting up close)
    "head_markers": dict(image_topic="/camera/color/image_raw", info_topic="/camera/color/camera_info",
                         depth_topic="", max_rate=10.0),
}
SIM_TOPICS = {
    # the sim's head depth isn't aligned to its color image: don't use it
    "head": dict(image_topic="/camera/color/image_raw", info_topic="/camera/color/camera_info", depth_topic=""),
    "gripper": dict(image_topic="/gripper_camera/image_raw", info_topic="/gripper_camera/camera_info", depth_topic=""),
    "head_markers": dict(image_topic="/camera/color/image_raw", info_topic="/camera/color/camera_info", depth_topic=""),
}


def quat_to_R(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def draw(bgr, m, fps, name, view=None):
    """The debug image, UPRIGHT (the head camera is mounted sideways: its raw image is turned
    90 deg; this is the view the detectors see)."""
    import cv2
    img = view.image(bgr).copy() if view is not None else bgr.copy()
    if m is not None:
        box = view.box_from_raw(m.box_raw) if view is not None else m.box_raw
        x1, y1, x2, y2 = (int(v) for v in box)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(img, f"{m.method} {m.point[2] * 100:.0f}cm +-{m.sigma[2] * 100:.0f}", (x1, max(14, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)
    cv2.putText(img, f"{name} {fps:.1f} fps", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    return img


def main(argv=None):
    import rclpy
    import rclpy.duration
    import rclpy.time
    import tf2_ros
    from water_bottle_robot.perception.ros_image import ImageBridge as CvBridge
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CameraInfo, Image
    from std_msgs.msg import String
    from std_srvs.srv import SetBool, Trigger

    from water_bottle_robot.perception.detection import make_detector

    class CameraWorker:
        def __init__(self, node, name, cfg):
            self.skips, self.cands = {}, 0      # diagnostics in /bottle/state
            self.node, self.name, self.cfg = node, name, cfg
            shift = 0.0 if cfg["feature_height"] < 0 else node.bottle_height / 2 - cfg["feature_height"]
            self.pipeline = CameraPipeline(name, make_detector(cfg["detector"], node.diameter / 2), node.diameter,
                                           up_shift=shift)
            self.K, self.latest, self.latest_depth = None, None, None
            self.frame_t = None                 # time.time() of the last image received (stall check)
            self.cv = threading.Condition()
            self.fps, self.ms, self._times = 0.0, 0.0, []
            # RELIABLE on the robot: a 1280x720 frame is split into hundreds of packets, and best-effort
            # drops the whole frame if one is lost: measured on the real Stretch, 15 Hz published ->
            # ~3-5 Hz received best-effort, 15 Hz reliable. (depth 1: still only the newest frame)
            rel = ReliabilityPolicy.RELIABLE if node.image_reliable else ReliabilityPolicy.BEST_EFFORT
            qos = QoSProfile(depth=1, reliability=rel)
            node.create_subscription(CameraInfo, cfg["info_topic"], self.on_info, qos)
            node.create_subscription(Image, cfg["image_topic"], self.on_image, qos)
            if cfg["depth_topic"]:
                node.create_subscription(Image, cfg["depth_topic"], self.on_depth, qos)
            self.debug = node.create_publisher(Image, f"/bottle/debug/{name}", 1) if node.debug_images else None
            threading.Thread(target=self.loop, daemon=True).start()

        def on_info(self, msg):
            self.K = Intrinsics.from_camera_info(msg)

        def on_image(self, msg):
            self.frame_t = time.time()
            with self.cv:
                self.latest = msg
                self.cv.notify()

        def on_depth(self, msg):
            self.latest_depth = msg

        def loop(self):
            period = 1.0 / max(0.1, self.cfg["max_rate"])
            while rclpy.ok():
                with self.cv:
                    while self.latest is None:
                        self.cv.wait(0.5)
                    msg, self.latest = self.latest, None
                t0 = time.monotonic()
                try:
                    self.process(msg)
                except Exception as e:   # keep the worker alive; report
                    self.node.get_logger().warn(f"{self.name}: {e}", throttle_duration_sec=5.0)
                self._times = (self._times + [time.monotonic()])[-10:]
                if len(self._times) > 1:
                    self.fps = (len(self._times) - 1) / (self._times[-1] - self._times[0])
                time.sleep(max(0.0, period - (time.monotonic() - t0)))

        def process(self, msg):
            n = self.node
            if self.K is None:
                return
            frame = msg.header.frame_id
            try:
                # the camera's pose WHEN THE IMAGE WAS TAKEN: with the latest transform instead, a
                # frame captured while the base moved lands a few cm off (and the tracker re-locks)
                try:
                    tf = n.tf_buffer.lookup_transform(n.fixed_frame, frame, rclpy.time.Time.from_msg(msg.header.stamp),
                                                      timeout=rclpy.duration.Duration(seconds=0.1))
                except Exception:
                    tf = n.tf_buffer.lookup_transform(n.fixed_frame, frame, rclpy.time.Time())
            except Exception as e:
                n.get_logger().warn(f"{self.name}: no TF {n.fixed_frame} <- {frame}: {e}", throttle_duration_sec=5.0)
                return
            q, tr = tf.transform.rotation, tf.transform.translation
            R = quat_to_R(q.x, q.y, q.z, q.w)
            up = R.T @ np.array([0.0, 0.0, 1.0])            # fixed frame's up, in the camera
            bgr = n.bridge.imgmsg_to_cv2(msg, "bgr8")
            depth = None
            dm = self.latest_depth
            if dm is not None:
                d = n.bridge.imgmsg_to_cv2(dm)
                depth = d.astype(np.float32) / (1000.0 if d.dtype == np.uint16 else 1.0)
                if depth.shape[:2] != bgr.shape[:2]:
                    depth = None                             # not aligned to color: skip
            tr3 = (tr.x, tr.y, tr.z)

            def accept(meas):
                # the pipeline tries the next candidate in the frame if this one can't be the bottle
                zf, _ = camera_to_fixed(meas.point, meas.sigma, R, tr3)
                if n.on_robot(zf):       # the head looking down sees its own base, mast, status light
                    self.skips["robot"] = self.skips.get("robot", 0) + 1
                    n.get_logger().info(f"{self.name}: skipped a detection on the robot itself",
                                        throttle_duration_sec=2.0)
                    return False
                if self.name == "head" and n.at_gripper(zf):
                    self.skips["gripper"] = self.skips.get("gripper", 0) + 1
                    n.get_logger().info(f"{self.name}: skipped a detection at the (empty) gripper",
                                        throttle_duration_sec=2.0)
                    return False
                if not n.height_range[0] <= zf[2] <= n.height_range[1]:   # under the floor / too high
                    self.skips["height"] = self.skips.get("height", 0) + 1
                    n.get_logger().info(f"{self.name}: skipped a detection {zf[2]:+.2f} m above the floor",
                                        throttle_duration_sec=2.0)
                    return False
                return True
            m = self.pipeline.process(bgr, self.K, tuple(up), depth=depth, stamp=time.time(), accept=accept)
            if depth is not None and n.map is not None:
                n.add_to_map(depth, self.K, R, tr3)
            self.ms = self.pipeline.last_ms
            self.cands = getattr(self.pipeline, "last_count", 0)
            if m is not None:
                z, C = camera_to_fixed(m.point, m.sigma, R, tr3)
                with n.lock:
                    n.tracker.update(z, C, time.time(), self.name)
                    # this camera's own latest measurement (not fused): the grasp check compares the
                    # head's before/after-lift views, which share any bias (e.g. fingers over the band)
                    self.last_meas = (time.time(), [float(v) for v in z])
            if self.debug is not None and self.debug.get_subscription_count() > 0:
                vis = draw(bgr, m, self.fps, self.name, getattr(self.pipeline, "last_view", None))
                if vis.shape[1] > 800:          # half size is plenty to look at, and cheaper to send
                    import cv2
                    vis = cv2.resize(vis, (vis.shape[1] // 2, vis.shape[0] // 2), interpolation=cv2.INTER_AREA)
                img = n.bridge.cv2_to_imgmsg(vis, "bgr8")
                img.header = msg.header
                self.debug.publish(img)

    class BottleLocalizer(Node):
        def __init__(self):
            super().__init__("bottle_localizer")
            p = self.declare_parameter
            sim = p("sim", False).value
            # see CameraWorker: reliable on the real robot; the sim's ROS runs were validated best-effort
            self.image_reliable = p("image_reliable", not sim).value
            # the bottle file (config/bottle.yaml) gives the defaults below; a -p on the command line still wins
            bottle_file = p("bottle_file", "").value
            prof = {}
            if bottle_file:
                from water_bottle_robot import bottle_profile
                bottle = bottle_profile.load(bottle_file)
                for s in bottle.problems():
                    self.get_logger().warn(f"bottle file: {s}")
                prof = bottle.localizer_params()
                self.get_logger().info(f"bottle file {bottle_profile.resolve(bottle_file)}: {bottle.name}")
            self.diameter = p("diameter", prof.get("diameter", 0.047)).value
            self.bottle_height = p("bottle_height", prof.get("bottle_height", 0.27)).value
            self.fixed_frame = p("fixed_frame", "odom").value
            self.height_range = tuple(p("height_range", [0.05, 1.80]).value)
            self.debug_images = p("debug_images", True).value
            self.tracker = BottleTracker(TrackerConfig(q=p("q", 0.03).value))
            self.lock = threading.Lock()
            self.bridge = CvBridge()
            self.tf_buffer = tf2_ros.Buffer()
            self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
            self.workers = []
            for cam in ("head", "gripper", "head_markers"):
                base = {**DEFAULTS[cam], **(SIM_TOPICS[cam] if sim else {})}
                cfg = {k: p(f"{cam}.{k}", v).value for k, v in base.items()}
                default = "" if cam == "head_markers" else "yolo:yolo11n.pt@320"
                cfg["detector"] = p(f"{cam}.detector", prof.get(f"{cam}.detector", default)).value
                if not cfg["detector"]:
                    continue                         # head_markers: only with a bottle file that has markers
                # height of the detected feature above the bottle's bottom (m); -1 = the whole bottle
                # (YOLO box, collar/coaster markers already point at its middle)
                cfg["feature_height"] = p(f"{cam}.feature_height", prof.get(f"{cam}.feature_height", -1.0)).value
                if p(f"{cam}.enabled", True).value:
                    self.workers.append(CameraWorker(self, cam, cfg))
                    self.get_logger().info(f"{cam}: {cfg['image_topic']} with {cfg['detector']}")
            from nav_msgs.msg import OccupancyGrid
            from water_bottle_robot.perception.occupancy import LocalMap
            self.map = LocalMap(size=p("map.size", 8.0).value) if p("map.enabled", True).value else None
            self.pub_map = self.create_publisher(OccupancyGrid, "/bottle/obstacles", 1)
            self.pub_map_high = self.create_publisher(OccupancyGrid, "/bottle/obstacles_high", 1)
            self.create_timer(1.0, self.publish_map)
            self.pub_state = self.create_publisher(String, "/bottle/state", 10)
            self.pub_est = self.create_publisher(PoseWithCovarianceStamped, "/bottle/estimate", 10)
            self.create_service(Trigger, "/bottle/reset", self.on_reset)
            self.create_service(Trigger, "/bottle/clear_map", self.on_clear_map)
            self.gripper_empty = False
            self.create_service(SetBool, "/bottle/gripper_empty", self.on_gripper_empty)
            self.create_timer(0.1, self.publish)
            self._checked_frame = False
            self._t_start = time.time()

        def on_robot(self, z):
            """Is the point (fixed frame) inside the robot's own base footprint (any height: the
            base, mast and lift carriage)? The bottle can't be there; the gripper (holding it)
            is outside. On robot 3061 the color detector found green-ish bits of the robot."""
            if self.fixed_frame == "base_link":
                x, y = z[0], z[1]
            else:
                try:
                    tf = self.tf_buffer.lookup_transform(self.fixed_frame, "base_link", rclpy.time.Time()).transform
                except Exception:
                    return False
                q = tf.rotation
                yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
                dx, dy = z[0] - tf.translation.x, z[1] - tf.translation.y
                x, y = math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy
            x0, x1, y0, y1 = FOOTPRINT
            m = 0.05
            return x0 - m <= x <= x1 + m and y0 - m <= y <= y1 + m

        GRIPPER_R, GRIPPER_DZ = 0.06, 0.10   # m: the false sighting was 1.6 cm from the grasp point;
                                             # the reach stops 8 cm short of the bottle

        def at_gripper(self, z):
            """Is the point (fixed frame) at the robot's own gripper, while the gripper is empty?"""
            if not self.gripper_empty:
                return False
            try:
                g = self.tf_buffer.lookup_transform(self.fixed_frame, "link_grasp_center",
                                                    rclpy.time.Time()).transform.translation
            except Exception:
                return False
            return math.hypot(z[0] - g.x, z[1] - g.y) <= self.GRIPPER_R and abs(z[2] - g.z) <= self.GRIPPER_DZ

        def on_gripper_empty(self, req, resp):
            self.gripper_empty = bool(req.data)
            resp.success, resp.message = True, f"gripper_empty={self.gripper_empty}"
            return resp

        def add_to_map(self, depth, K, R, t):
            """Head depth -> obstacles, minus the bottle and the robot (its base and arm, from TF)."""
            with self.lock:
                e = self.tracker.estimate(time.time())
            ignore = [tuple(e.position[:2])] if e is not None else []
            try:
                bt = self.tf_buffer.lookup_transform(self.fixed_frame, "base_link", rclpy.time.Time()).transform
                b, q = bt.translation, bt.rotation
                g = self.tf_buffer.lookup_transform(self.fixed_frame, "link_grasp_center", rclpy.time.Time()).transform.translation
                lf = self.tf_buffer.lookup_transform(self.fixed_frame, "link_lift", rclpy.time.Time()).transform.translation
                a0 = self.tf_buffer.lookup_transform(self.fixed_frame, "link_arm_l0", rclpy.time.Time()).transform.translation
            except Exception:
                return
            # the arm's line (from its front, through the lift carriage) and how far its pulled-in
            # sections stick out past the carriage on the other side (~0.22 m on an SE3)
            ax, ay = lf.x - a0.x, lf.y - a0.y
            n = max(math.hypot(ax, ay), 1e-6)
            back = (lf.x + ax / n * 0.24, lf.y + ay / n * 0.24)
            s = 4
            Ks = Intrinsics(K.fx / s, K.fy / s, K.cx / s, K.cy / s, K.width // s, K.height // s)
            with self.lock:
                self.map.add_depth(depth[::s, ::s], Ks, R, t, ignore=ignore, stride=2)
                self.map.clear_disk(b.x, b.y, 0.36)
                # ...and the whole base, corners included (0.375 m out: the disk left the back
                # corners mapped on robot 3061, and every search turn was refused)
                yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
                self.map.clear_box(b.x, b.y, yaw, FOOTPRINT, 0.06)
                # the arm and the gripper: with the wrist straight out (travel pose) the curved
                # fingers reach ~0.18 m to either side of the arm's line (seen on the robot: they
                # were mapped as an obstacle next to it and blocked every turn)
                self.map.clear_capsule((b.x, b.y), (g.x, g.y), 0.22)
                # the arm's back end: pulled in, the telescoping sections stick out of the lift's
                # other side (seen by the head on the robot as a box ~0.35 m to its left)
                self.map.clear_capsule((a0.x, a0.y), back, 0.12)

        def publish_map(self):
            from water_bottle_robot.perception.occupancy import map_to_msg
            if self.map is None or not self._checked_frame:
                return
            stamp = self.get_clock().now().to_msg()
            with self.lock:
                msg = map_to_msg(self.map, self.fixed_frame, stamp)
                high = map_to_msg(self.map, self.fixed_frame, stamp, high=True)
            self.pub_map_high.publish(high)      # first: pickup_ros pairs it with the next /bottle/obstacles
            self.pub_map.publish(msg)

        def on_clear_map(self, req, resp):
            with self.lock:
                if self.map is not None:
                    self.map.clear()
            resp.success, resp.message = True, "obstacle map cleared"
            return resp

        def on_reset(self, req, resp):
            with self.lock:
                self.tracker.reset()
            resp.success, resp.message = True, "forgot the bottle"
            return resp

        def publish(self):
            if not self._checked_frame:
                if not self.tf_buffer.can_transform(self.fixed_frame, "base_link", rclpy.time.Time()):
                    if self.fixed_frame != "base_link" and time.time() - self._t_start > 5.0:
                        # stretch_driver only publishes odom with broadcast_odom_tf:=True
                        self.get_logger().warn(f"no '{self.fixed_frame}' frame in TF after 5 s: using base_link. "
                                               "The estimate then moves with the robot; start the driver with "
                                               "broadcast_odom_tf:=True for pickup_ros.")
                        with self.lock:
                            self.fixed_frame = "base_link"
                            self.tracker.reset()
                    return
                self._checked_frame = True
            with self.lock:
                e = self.tracker.estimate(time.time())
            # cands: detections in the last frame; skips: candidates dropped so far, by reason
            cams = {w.name: {"fps": round(w.fps, 1), "detect_ms": round(w.ms, 1),
                             "method": (w.pipeline.last_box is not None),
                             "cands": getattr(w, "cands", 0), "skips": dict(getattr(w, "skips", {})),
                             "frame_age": None if w.frame_t is None else round(time.time() - w.frame_t, 2),
                             "detector": w.cfg["detector"]}
                    for w in self.workers}
            for w in self.workers:
                lm = getattr(w, "last_meas", None)
                if lm is not None:
                    cams[w.name]["meas"] = {"t": round(lm[0], 3), "position": lm[1]}
            state = {"frame": self.fixed_frame, "seen": e is not None, "cameras": cams}
            if e is not None:
                state.update(position=e.position.tolist(), cov=e.cov.tolist(), age=round(e.age, 3),
                             sources={k: round(v, 3) for k, v in e.sources.items()}, n=e.n,
                             generation=e.generation, stamp=time.time())
                msg = PoseWithCovarianceStamped()
                msg.header.frame_id = self.fixed_frame
                msg.header.stamp = self.get_clock().now().to_msg()
                msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z = e.position
                msg.pose.pose.orientation.w = 1.0
                cov = np.zeros((6, 6))
                cov[:3, :3] = e.cov
                cov[3:, 3:] = np.eye(3) * 1e3
                msg.pose.covariance = cov.ravel().tolist()
                self.pub_est.publish(msg)
            self.pub_state.publish(String(data=json.dumps(state)))

    rclpy.init(args=argv)
    node = BottleLocalizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
