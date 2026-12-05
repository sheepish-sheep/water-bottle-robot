"""
sensor_msgs/Image <-> numpy without cv_bridge.

cv_bridge (ROS Humble, built against OpenCV 4) breaks when a newer OpenCV is the one Python
imports: OpenCV 5 renumbered the image types (CV_8UC3 is 64, not 16), so cv2_to_imgmsg raises
KeyError on every frame. Robot stretch-se3-3134 has opencv-contrib-python 5.1 in ~/.local.
This drop-in (same two methods) only uses numpy, so it works with any OpenCV.
"""
import array

import numpy as np

# encoding -> (numpy dtype, channels, channel order to get BGR from it, or None)
_ENC = {
    "bgr8": (np.uint8, 3, None),
    "rgb8": (np.uint8, 3, [2, 1, 0]),
    "bgra8": (np.uint8, 4, [0, 1, 2]),
    "rgba8": (np.uint8, 4, [2, 1, 0]),
    "mono8": (np.uint8, 1, None),
    "8UC1": (np.uint8, 1, None),
    "8UC3": (np.uint8, 3, None),
    "mono16": (np.uint16, 1, None),
    "16UC1": (np.uint16, 1, None),
    "32FC1": (np.float32, 1, None),
}


def imgmsg_to_array(msg):
    """The image as stored: (h, w) or (h, w, c), honouring row padding and byte order."""
    if msg.encoding not in _ENC:
        raise ValueError(f"unsupported image encoding {msg.encoding!r}")
    dt, ch, _ = _ENC[msg.encoding]
    dt = np.dtype(dt).newbyteorder(">" if msg.is_bigendian else "<")
    row = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step)
    a = row[:, :msg.width * ch * dt.itemsize].copy().view(dt)
    a = a.reshape(msg.height, msg.width, ch) if ch > 1 else a.reshape(msg.height, msg.width)
    return a.astype(a.dtype.newbyteorder("="), copy=False)


def imgmsg_to_bgr(msg):
    a = imgmsg_to_array(msg)
    dt, ch, order = _ENC[msg.encoding]
    if ch == 1:
        if a.dtype != np.uint8:
            a = np.clip(a / max(float(a.max()), 1.0) * 255.0, 0, 255).astype(np.uint8)
        return np.repeat(a[:, :, None], 3, axis=2)
    if order is not None:
        a = a[:, :, order]
    return np.ascontiguousarray(a[:, :, :3])


def array_to_imgmsg(a, encoding):
    from sensor_msgs.msg import Image
    a = np.ascontiguousarray(a)
    dt, ch, _ = _ENC[encoding]
    if a.dtype != np.dtype(dt) or (a.shape[2] if a.ndim == 3 else 1) != ch:
        raise ValueError(f"array {a.dtype} {a.shape} doesn't match encoding {encoding}")
    m = Image()
    m.height, m.width = int(a.shape[0]), int(a.shape[1])
    m.encoding = encoding
    m.is_bigendian = 0
    m.step = int(a.strides[0])
    # an array.array, not bytes: given bytes, the generated message setter checks every byte in
    # Python (0.13 s for a 1280x720 frame: the head overlay dropped the detector to ~4 fps)
    m.data = array.array("B", a.tobytes())
    return m


class ImageBridge:
    """The two cv_bridge.CvBridge methods we use, without cv_bridge."""

    def imgmsg_to_cv2(self, msg, desired_encoding="passthrough"):
        if desired_encoding in ("passthrough", None):
            return imgmsg_to_array(msg)
        if desired_encoding == "bgr8":
            return imgmsg_to_bgr(msg)
        raise ValueError(f"unsupported desired encoding {desired_encoding!r}")

    def cv2_to_imgmsg(self, img, encoding="passthrough"):
        if encoding == "passthrough":
            encoding = {np.dtype(np.uint8): "mono8", np.dtype(np.uint16): "16UC1",
                        np.dtype(np.float32): "32FC1"}[img.dtype] if img.ndim == 2 else "bgr8"
        return array_to_imgmsg(img, encoding)
