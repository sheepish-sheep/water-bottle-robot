#!/usr/bin/env python3
"""
Video of a local_nav sim run (scripts/run_local_nav_sim.sh): the recorded odom trace replayed in
the same MuJoCo table scene (left: a 3/4 view, the base pose set from odom each frame), next to
Nav2's global costmap with our /bottle/obstacles layer, the plan and the driven path (right).

    MUJOCO_GL=egl python3 -m water_bottle_robot.tools.local_nav_video \\
        [--run ~/ros2_ws/artifacts/nav_staging/local_nav] [--scene "look=clear;table=1.4,0,1.5708,0.74;bottle=1.3,0.1"]

Writes RUN.mp4 (and RUN.gif). A replay of the recorded poses, not a new simulation: what the
robot did in the run, rendered.
"""
import argparse
import json
import math
import os

import cv2
import numpy as np


def footprint_corners(x, y, yaw):
    from water_bottle_robot.perception.occupancy import FOOTPRINT
    x0, x1, y0, y1 = FOOTPRINT
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + c * u - s * v, y + s * u + c * v) for u, v in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=os.path.expanduser("~/ros2_ws/artifacts/nav_staging/local_nav"))
    ap.add_argument("--scene", default="look=clear;table=1.4,0,1.5708,0.74;bottle=1.3,0.1")
    ap.add_argument("--speed", type=float, default=2.0, help="playback speed")
    ap.add_argument("--fps", type=float, default=10.0)
    args = ap.parse_args()

    run = json.load(open(args.run + ".json"))
    maps = np.load(args.run + "_maps.npz", allow_pickle=True)
    trace = np.array(run["trace"])
    goal = run["goal"]
    plans = list(maps["plans"])

    # --- right panel: costmap background, world (x, y) -> pixel
    H = W = 480
    xmin, xmax, ymax = -1.0, 3.4, 2.2
    sx = W / (xmax - xmin)

    def px(x, y):
        return int(round((x - xmin) * sx)), int(round((ymax - y) * sx))

    bg = np.full((H, W, 3), 255, np.uint8)
    g = maps["global_cost"]
    ox, oy, r = maps["global_origin"]
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            v = g[i, j]
            if v > 0:
                a, b = px(ox + j * r, oy + (i + 1) * r)
                c2, d = px(ox + (j + 1) * r, oy + i * r)
                shade = int(255 - 2.2 * min(100, v))
                cv2.rectangle(bg, (a, b), (c2, d), (shade, shade, shade), -1)
    if run.get("table"):
        cx, cy, tx, ty = run["table"]
        cv2.rectangle(bg, px(cx - tx / 2, cy + ty / 2), px(cx + tx / 2, cy - ty / 2), (40, 40, 200), -1)
    if plans:
        pl = np.asarray(plans[0], float)
        cv2.polylines(bg, [np.array([px(*p) for p in pl], np.int32)], False, (220, 160, 60), 2)
    gx, gy, gyaw = goal
    cv2.arrowedLine(bg, px(gx, gy), px(gx + 0.3 * math.cos(gyaw), gy + 0.3 * math.sin(gyaw)), (0, 140, 255), 3,
                    tipLength=0.35)
    for t, (txt, col) in enumerate([("Nav2 costmap (odom, rolling)", (90, 90, 90)),
                                    ("table top: /bottle/obstacles", (40, 40, 200)),
                                    ("Nav2 plan", (220, 160, 60)), ("driven (odom)", (40, 160, 40)), ("goal", (0, 140, 255))]):
        cv2.putText(bg, txt, (8, H - 90 + 17 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

    # --- left panel: replay in MuJoCo
    import mujoco
    from water_bottle_robot.sim.pickup_scene import build_pickup_model
    from water_bottle_robot.sim.spawn_driver import parse_pickup_scene
    m, _ = build_pickup_model(parse_pickup_scene(args.scene))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    ren = mujoco.Renderer(m, H, 640)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (1.2, 0.0, 0.3)
    cam.distance, cam.elevation, cam.azimuth = 4.4, -58.0, 90.0      # from the -y side: x to the right, as on the map
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False

    step = max(1, int(round(args.speed * 10.0 / args.fps)))     # the trace is ~10 Hz
    out = args.run + ".mp4"
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (640 + W, H))
    gif = []
    idx = list(range(0, len(trace), step)) + [len(trace) - 1] * int(args.fps * 2)    # hold the end 2 s
    for k in idx:
        x, y, yaw = trace[k]
        d.qpos[0:3] = (x, y, 0.0)
        d.qpos[3:7] = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
        mujoco.mj_forward(m, d)
        ren.update_scene(d, cam, opt)
        left = cv2.cvtColor(ren.render(), cv2.COLOR_RGB2BGR)
        cv2.putText(left, f"t = {k / 10.0:4.1f} s  (x{args.speed:.0f})", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (20, 20, 20), 2, cv2.LINE_AA)
        right = bg.copy()
        cv2.polylines(right, [np.array([px(p[0], p[1]) for p in trace[:k + 1]], np.int32)], False, (40, 160, 40), 2)
        cv2.polylines(right, [np.array([px(*c) for c in footprint_corners(x, y, yaw)], np.int32)], True, (40, 160, 40), 2)
        frame = np.hstack([left, right])
        if k == idx[-1]:
            cv2.putText(frame, f"{'PASS' if run['pass'] else 'FAIL'}: {run['why']}", (10, H - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 120, 0) if run["pass"] else (0, 0, 200), 2, cv2.LINE_AA)
        vw.write(frame)
        gif.append(cv2.cvtColor(cv2.resize(frame, (560, 240)), cv2.COLOR_BGR2RGB))
    vw.release()
    try:
        from PIL import Image
        ims = [Image.fromarray(f) for f in gif]
        ims[0].save(args.run + ".gif", save_all=True, append_images=ims[1:], duration=int(1000 / args.fps), loop=0)
        print("wrote", out, args.run + ".gif")
    except Exception as e:
        print("wrote", out, f"(no gif: {e})")


if __name__ == "__main__":
    main()
