"""
Draw an obstacle map the pickup saved (map_*.npz, written when a search turn was blocked) to a
PNG, in the robot's frame at that moment: x forward (up), y left. Low obstacles grey, high ones
(above 0.8 m: people, shelves) red, the lidar scan green, the robot's base and stowed-gripper
boxes outlined.

    ros2 run water_bottle_robot show_map ~/ament_ws/artifacts/pickup_real/map_..._turn_blocked.npz
    # -> the same path with .png
"""
import argparse
import math
import sys

import numpy as np


def render(path, out=None, view=1.5, px_per_m=200):
    import cv2
    from water_bottle_robot.perception.occupancy import ARM_BOX, FOOTPRINT
    d = np.load(path)
    occ, high = d["occupied"], d["occupied_high"]
    origin, res, (x, y, yaw) = d["origin"], float(d["res"]), d["pose"]
    n = int(2 * view * px_per_m)
    img = np.full((n, n, 3), 255, np.uint8)
    c, s = math.cos(yaw), math.sin(yaw)

    def to_px(bx, by):          # robot frame -> image: x forward = up, y left = left
        return int(n / 2 - by * px_per_m), int(n / 2 - bx * px_per_m)

    half = max(1, int(res * px_per_m / 2))
    for grid, color in ((occ, (150, 150, 150)), (high, (40, 40, 220))):
        for i, j in np.argwhere(grid):
            wx, wy = origin[0] + (i + 0.5) * res - x, origin[1] + (j + 0.5) * res - y
            bx, by = c * wx + s * wy, -s * wx + c * wy
            if abs(bx) < view and abs(by) < view:
                u, v = to_px(bx, by)
                cv2.rectangle(img, (u - half, v - half), (u + half, v + half), color, -1)
    for wx, wy in (d["scan"] if "scan" in d.files else []):
        bx, by = c * (wx - x) + s * (wy - y), -s * (wx - x) + c * (wy - y)
        if abs(bx) < view and abs(by) < view:
            cv2.circle(img, to_px(bx, by), 2, (0, 140, 0), -1)
    for box, color in ((FOOTPRINT, (0, 0, 0)), (ARM_BOX, (200, 120, 0))):
        x0, x1, y0, y1 = box
        cv2.rectangle(img, to_px(x1, y1), to_px(x0, y0), color, 2)
    for r_m in (0.5, 1.0):
        cv2.circle(img, to_px(0, 0), int(r_m * px_per_m), (220, 220, 220), 1)
    cv2.arrowedLine(img, to_px(0, 0), to_px(0.3, 0), (0, 160, 0), 2)
    cv2.putText(img, "forward", to_px(0.33, 0.05), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 160, 0), 1)
    cv2.putText(img, "grey: low  red: high (>0.8 m)  green: lidar  rings: 0.5, 1 m", (8, n - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    out = out or path.rsplit(".", 1)[0] + ".png"
    cv2.imwrite(out, img)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("map", help="map_*.npz saved by pickup_ros")
    ap.add_argument("--out", help="PNG path (default: next to the map)")
    ap.add_argument("--view", type=float, default=1.5, help="m around the robot to draw (default 1.5)")
    args = ap.parse_args(argv)
    print(render(args.map, args.out, args.view))
    return 0


if __name__ == "__main__":
    sys.exit(main())
