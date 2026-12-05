#!/usr/bin/env python3
"""
Label training images of YOUR bottle automatically, to fine-tune YOLO on it.

The generic COCO "bottle" class is unreliable on a small clear bottle (and on
rendered ones it's near useless). The fix is to fine-tune on images of the real
bottle, which needs boxes drawn on thousands of frames. This draws them for you:
stand the bottle on the coaster mat (the ArUco marker beside the bottle spot,
docs/bottle_pickup.md). The marker's pose and the bottle's known size give the
bottle's exact place in every frame, so each frame gets a box with no hand labelling.
The bottle itself carries nothing, so the model learns the plain bottle.

    # on the robot, with the cameras running; move the head/arm/base around while it records
    ros2 run water_bottle_robot collect_bottle_data --out ~/bottle_data \\
        --topic /camera/color/image_raw --marker-size 0.12 --offset 0,0.12 --radius 0.0235 --height 0.27
    # then train (a laptop GPU is much faster than the robot)
    yolo detect train data=~/bottle_data/dataset.yaml model=yolo11n.pt imgsz=320 epochs=60
    # and use it: class 0 is "bottle" in your dataset
    -p gripper.detector:=yolo:runs/detect/train/weights/best.pt@320#0

Move the mat around the room between recordings (different backgrounds, light),
and record from both cameras.
"""
import argparse
import math
import os
import sys
import time

import numpy as np


def cylinder_box(R, t, K, offset, radius, height, view=None, n=24):
    """Image box (x1, y1, x2, y2) of the bottle standing on the mat, or None if it's off-image.
    R, t: the marker's pose in the camera (OpenCV, from solvePnP). offset: the bottle spot's
    (x, y) in the marker's frame (on the paper). The bottle's axis is the marker's normal.
    view: an UprightView: the box is then in the rotated (upright) image."""
    R, t = np.asarray(R, float), np.asarray(t, float).ravel()
    base = np.array([offset[0], offset[1], 0.0])
    pts = []
    for h in np.linspace(0, height, 6):
        for a in np.linspace(0, 2 * math.pi, n, endpoint=False):
            pts.append(base + np.array([radius * math.cos(a), radius * math.sin(a), h]))
    P = (R @ np.array(pts).T).T + t
    if view is not None:
        P = np.array([view.point_from_raw(p) for p in P])
        K = view.K
    if np.any(P[:, 2] <= 0.05):
        return None
    u = K.fx * P[:, 0] / P[:, 2] + K.cx
    v = K.fy * P[:, 1] / P[:, 2] + K.cy
    x1, y1, x2, y2 = u.min(), v.min(), u.max(), v.max()
    W, H = K.width, K.height
    cx1, cy1, cx2, cy2 = max(0, x1), max(0, y1), min(W - 1, x2), min(H - 1, y2)
    if cx2 - cx1 < 6 or cy2 - cy1 < 6:
        return None
    if (cx2 - cx1) * (cy2 - cy1) < 0.6 * (x2 - x1) * (y2 - y1):    # mostly off the image: skip
        return None
    return (cx1, cy1, cx2, cy2)


def marker_pose(bgr, K, marker_id, size):
    """(R, t) of the marker in the camera, or None."""
    import cv2
    d = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250),
                                cv2.aruco.DetectorParameters())
    corners, ids, _ = d.detectMarkers(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return None
    for c, i in zip(corners, ids.ravel()):
        if int(i) == marker_id:
            s = size / 2
            obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float32)
            Km = np.array([[K.fx, 0, K.cx], [0, K.fy, K.cy], [0, 0, 1]])
            ok, rv, tv = cv2.solvePnP(obj, c.reshape(4, 2).astype(np.float32), Km, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if ok:
                return cv2.Rodrigues(rv)[0], tv.ravel()
    return None


def yolo_label(box, W, H, cls=0):
    x1, y1, x2, y2 = box
    return f"{cls} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n"


class Writer:
    def __init__(self, out, val_every=10):
        self.out, self.val_every, self.n = os.path.expanduser(out), val_every, 0
        for split in ("train", "val"):
            os.makedirs(os.path.join(self.out, "images", split), exist_ok=True)
            os.makedirs(os.path.join(self.out, "labels", split), exist_ok=True)
        with open(os.path.join(self.out, "dataset.yaml"), "w") as f:
            f.write(f"path: {self.out}\ntrain: images/train\nval: images/val\nnames:\n  0: bottle\n")

    def add(self, bgr, box, tag=""):
        import cv2
        self.n += 1
        split = "val" if self.n % self.val_every == 0 else "train"
        name = f"{tag}{time.strftime('%Y%m%d_%H%M%S')}_{self.n:06d}"
        cv2.imwrite(os.path.join(self.out, "images", split, name + ".jpg"), bgr)
        H, W = bgr.shape[:2]
        with open(os.path.join(self.out, "labels", split, name + ".txt"), "w") as f:
            f.write(yolo_label(box, W, H))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="~/bottle_data")
    ap.add_argument("--topic", default="/camera/color/image_raw")
    ap.add_argument("--info", default=None, help="camera_info topic (default: next to the image topic)")
    ap.add_argument("--marker-id", type=int, default=20)
    ap.add_argument("--marker-size", type=float, default=0.12)
    ap.add_argument("--offset", default="0,0.12", help="bottle spot in the marker's frame: x,y (m)")
    ap.add_argument("--radius", type=float, default=0.0235)
    ap.add_argument("--height", type=float, default=0.27)
    ap.add_argument("--rate", type=float, default=2.0, help="frames saved per second")
    args = ap.parse_args(argv)
    import rclpy
    from water_bottle_robot.perception.ros_image import ImageBridge as CvBridge
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CameraInfo, Image
    from water_bottle_robot.perception.bottle_geometry import Intrinsics
    from water_bottle_robot.perception.views import UprightView
    offset = tuple(float(v) for v in args.offset.split(","))
    info_topic = args.info or args.topic.rsplit("/", 1)[0] + "/camera_info"
    rclpy.init()
    node = rclpy.create_node("collect_bottle_data")
    bridge, w = CvBridge(), Writer(args.out)
    state = {"K": None, "last": 0.0, "saved": 0, "seen": 0}
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)

    def on_info(msg):
        state["K"] = Intrinsics.from_camera_info(msg)

    def on_image(msg):
        if state["K"] is None or time.time() - state["last"] < 1.0 / args.rate:
            return
        bgr = bridge.imgmsg_to_cv2(msg, "bgr8")
        pose = marker_pose(bgr, state["K"], args.marker_id, args.marker_size)
        if pose is None:
            return
        state["seen"] += 1
        # save UPRIGHT images (what the detector is fed): the mat lies flat, so its normal is "up"
        view = UprightView.make(state["K"], pose[0][:, 2])
        box = cylinder_box(*pose, state["K"], offset, args.radius, args.height, view=view)
        if box is None:
            return
        w.add(view.image(bgr), box, tag=args.topic.strip("/").replace("/", "_") + "_")
        state["last"] = time.time()
        state["saved"] += 1
        if state["saved"] % 20 == 0:
            node.get_logger().info(f"saved {state['saved']} labelled frames in {w.out}")
    node.create_subscription(CameraInfo, info_topic, on_info, qos)
    node.create_subscription(Image, args.topic, on_image, qos)
    node.get_logger().info(f"recording {args.topic}: stand the bottle on the mat, move the cameras around")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    print(f"saved {state['saved']} frames to {w.out} (train: yolo detect train data={w.out}/dataset.yaml)")
    node.destroy_node()
    rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
