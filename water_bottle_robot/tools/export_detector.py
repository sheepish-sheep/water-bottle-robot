#!/usr/bin/env python3
"""
Make YOLO fast on the robot's CPU, and measure it.

    # once, on the robot: export to OpenVINO at 320 px (writes ~/models/yolo11n_320_openvino_model/)
    ros2 run water_bottle_robot export_detector --model yolo11n.pt --imgsz 320
    # how fast is a detector, on a saved image or one frame from a camera topic
    ros2 run water_bottle_robot export_detector --benchmark yolo:$HOME/models/yolo11n_320_openvino_model
    ros2 run water_bottle_robot export_detector --benchmark yolo:yolo11n.pt@640 --topic /gripper_camera/color/image_rect_raw

Then use the exported folder in the detector spec, e.g.
    bottle_localizer --ros-args -p gripper.detector:=yolo:$HOME/models/yolo11n_320_openvino_model

Why it's faster (measured on the VM, 4 ARM cores; numbers on the robot's NUC 12 will differ):
    yolov8n  PyTorch  640 px   0.8 fps   (the old gripper_bottle_detector)
    yolov8n  OpenVINO 320 px    26 fps
    yolo11n  OpenVINO 320 px    46 fps
- input size: the camera frames are small (424x240 gripper); 640 pads them to 640x640, 4x the work
- OpenVINO: Intel's runtime for Intel CPUs (and the NUC's Iris Xe GPU: --device intel:gpu)
- yolo11n: same size class as yolov8n, cheaper on CPU here
INT8 quantization (--int8) adds little for nano models and costs accuracy; try it last.

Install (robot): pip3 install ultralytics openvino "numpy<2" "opencv-python<4.12"
(the pins keep ROS Humble's cv_bridge working).
"""
import argparse
import os
import shutil
import sys
import time

import numpy as np


def export(model, imgsz, fmt, int8, out_dir):
    from ultralytics import YOLO
    os.makedirs(out_dir, exist_ok=True)
    y = YOLO(model)
    path = y.export(format=fmt, imgsz=imgsz, int8=int8, verbose=False)
    stem = os.path.splitext(os.path.basename(model))[0]
    dst = os.path.join(out_dir, f"{stem}_{imgsz}{'_int8' if int8 else ''}_{fmt}" + (".onnx" if fmt == "onnx" else "_model"))
    if os.path.exists(dst):
        shutil.rmtree(dst) if os.path.isdir(dst) else os.remove(dst)
    shutil.move(path, dst)
    print(f"exported: {dst}\nuse:      yolo:{dst}@{imgsz}")
    return dst


def grab_frame(topic, timeout=10.0):
    import rclpy
    from water_bottle_robot.perception.ros_image import ImageBridge as CvBridge
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image
    rclpy.init()
    node = rclpy.create_node("benchmark_detector")
    got = []
    node.create_subscription(Image, topic, got.append, QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))
    t0 = time.time()
    while not got and time.time() - t0 < timeout:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    rclpy.shutdown()
    if not got:
        sys.exit(f"no image on {topic} in {timeout:.0f} s")
    return CvBridge().imgmsg_to_cv2(got[0], "bgr8")


def benchmark(spec, img, n=50):
    from water_bottle_robot.perception.detection import make_detector
    det = make_detector(spec)
    for _ in range(5):
        det.detect(img)
    t0 = time.perf_counter()
    for _ in range(n):
        dets = det.detect(img)
    ms = (time.perf_counter() - t0) / n * 1000
    print(f"{spec}: {ms:.1f} ms/frame = {1000 / ms:.1f} fps on a {img.shape[1]}x{img.shape[0]} image, "
          f"{len(dets)} bottle(s) found")
    return ms


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--format", default="openvino", choices=["openvino", "onnx"])
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--out", default=os.path.expanduser("~/models"))
    ap.add_argument("--benchmark", metavar="SPEC", help="time a detector spec instead of exporting")
    ap.add_argument("--image", help="image file for --benchmark (default: a blank 424x240 frame)")
    ap.add_argument("--topic", help="take one frame from this camera topic for --benchmark")
    ap.add_argument("-n", type=int, default=50)
    args = ap.parse_args(argv)
    if args.benchmark:
        if args.topic:
            img = grab_frame(args.topic)
        elif args.image:
            import cv2
            img = cv2.imread(args.image)
        else:
            img = np.zeros((240, 424, 3), np.uint8)
        benchmark(args.benchmark, img, args.n)
        return 0
    export(args.model, args.imgsz, args.format, args.int8, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
