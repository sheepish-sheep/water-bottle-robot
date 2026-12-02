#!/usr/bin/env python3
"""
Find-and-pick-up trials in MuJoCo, with real perception in the loop: the head and
gripper cameras are rendered, run through the same detectors and tracker as the
robot, and the task (manipulation/pickup_task.py) only sees the fused estimate.

    # one run with a video (third-person view + both camera views)
    python3 -m water_bottle_robot.sim.pickup_sim --look clear,tag --detector aruco:10@0.05 --video out.mp4
    # randomized batch
    python3 -m water_bottle_robot.sim.pickup_sim --trials 20 --seed 1 --look clear,sleeve --detector color:35-85
    # perfect detector + pixel noise (checks the task logic alone)
    python3 -m water_bottle_robot.sim.pickup_sim --trials 20 --detector oracle

Each trial randomizes where the table is (any direction, 1-2 m away, turned any
way), where the bottle stands on it, and the robot's starting heading, so the
robot has to search, drive, and line up every time.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass

import numpy as np

CTRL_DT = 0.01


@dataclass
class Trial:
    look: str = "clear,tag"
    head_detector: str = "aruco:10@0.05"
    gripper_detector: str = ""           # "" = same as head
    table_dist: float = 1.4              # m from the robot to the table's center
    table_dir: float = 0.0               # rad, direction of the table from the robot
    table_yaw: float = 0.0               # rad, how the table is turned
    bottle_edge: float = 0.12            # m, bottle from the table edge facing the robot
    bottle_slide: float = 0.0            # m, bottle along that edge from its middle
    table_height: float = 0.74
    start_yaw: float = 0.0               # robot's starting heading
    depth: str = "opaque"                # opaque | clear (the depth camera sees through the bottle)
    oracle_miss: float = 0.1
    senses_holding: bool = True          # False: like our real robot, the grasp is checked by vision
    bottle_side: int = 0                 # table edge the bottle stands at: 0 = facing the robot, 1-3 the others
    use_map: bool = True                 # plan the base route on the head camera's obstacle map
    scenario: str = "table"              # table | handoff (a person holds it out)
    person_dist: float = 1.3             # handoff: m from the robot to the bottle
    person_dir: float = 0.0              # handoff: rad
    hold_bottom: float = 0.7             # handoff: bottle bottom height (m)
    tremor: float = 0.004                # handoff: hand drift amplitude (m)
    release_delay: float = 0.6           # handoff: s after the robot grips before letting go
    seed: int = 0
    time_limit: float = 300.0


def random_trial(rng: random.Random, seed, look, head_detector, gripper_detector="", depth="opaque",
                 senses_holding=True, scenario="table", any_side=False):
    if scenario == "handoff":
        return Trial(look=look, head_detector=head_detector, gripper_detector=gripper_detector,
                     senses_holding=senses_holding, scenario="handoff", person_dist=rng.uniform(0.9, 1.6),
                     person_dir=rng.uniform(-math.pi, math.pi), hold_bottom=rng.uniform(0.6, 0.85),
                     tremor=rng.uniform(0.0, 0.006), release_delay=rng.uniform(0.3, 1.0),
                     start_yaw=rng.uniform(-math.pi, math.pi), depth=depth, seed=seed)
    return Trial(look=look, head_detector=head_detector, gripper_detector=gripper_detector,
                 senses_holding=senses_holding, bottle_side=rng.randrange(4) if any_side else 0,
                 table_dist=rng.uniform(1.0, 2.0), table_dir=rng.uniform(-math.pi, math.pi),
                 table_yaw=rng.uniform(-0.5, 0.5), bottle_edge=rng.uniform(0.08, 0.18),
                 bottle_slide=rng.uniform(-0.2, 0.2), table_height=rng.uniform(0.6, 0.8),
                 start_yaw=rng.uniform(-math.pi, math.pi), depth=depth, seed=seed)


def scene_for(t: Trial):
    from water_bottle_robot.sim.pickup_scene import PickupScene, TableSpec
    if t.scenario == "handoff":
        return PickupScene(look=t.look, person=True)
    size = (0.8, 0.5)
    c = (t.table_dist * math.cos(t.table_dir), t.table_dist * math.sin(t.table_dir))
    # the table's edge facing the robot: turn the table so its -x side faces the robot (+ table_yaw);
    # bottle_side picks which edge the bottle is at (0 = that near edge, 2 = the far one, 1/3 = the ends)
    yaw = t.table_dir + t.table_yaw
    a = yaw + math.pi + t.bottle_side * math.pi / 2
    edge_out = np.array([math.cos(a), math.sin(a)])                 # outward normal of that edge
    along = np.array([-math.sin(a), math.cos(a)])
    half = size[0] / 2 if t.bottle_side % 2 == 0 else size[1] / 2
    slide = t.bottle_slide if t.bottle_side % 2 == 0 else t.bottle_slide * 0.4
    b = np.array(c) + edge_out * (half - t.bottle_edge) + along * slide
    return PickupScene(look=t.look, bottle_xy=(float(b[0]), float(b[1])),
                       table=TableSpec(x=c[0], y=c[1], yaw=yaw, size=size, height=t.table_height),
                       coaster_yaw=yaw)


class HoldingPerson:
    """Holds the bottle out (with tremor) where the trial says, lets go once the robot's task
    reaches TAKE, then pulls the hand back."""
    HOLD = 0.045            # hand frame above the bottle's bottom
    HAND_TOP = 0.045        # top of the hand above the hand frame (handoff_sim)

    def __init__(self, m, d, t: Trial, rng):
        from water_bottle_robot.manipulation.handoff_scene import yaw_quat
        self.m, self.d, self.t, self.rng = m, d, t, rng
        self.hand, self.torso = m.body("person_hand").mocapid[0], m.body("person_torso").mocapid[0]
        self.dir = np.array([math.cos(t.person_dir), math.sin(t.person_dir), 0.0])
        self.pos = np.array([t.person_dist * self.dir[0], t.person_dist * self.dir[1], t.hold_bottom + self.HOLD])
        self.state, self.t_event, self.move = "HOLDING", None, None
        self.ph = [rng.uniform(0, 6.28) for _ in range(3)]
        self.fr = [rng.uniform(0.3, 0.8) for _ in range(3)]
        q = yaw_quat(math.atan2(-self.dir[1], -self.dir[0]))
        d.mocap_pos[self.hand], d.mocap_quat[self.hand] = self.pos, q
        d.mocap_pos[self.torso], d.mocap_quat[self.torso] = self.pos * [1, 1, 0] + 0.42 * self.dir, q
        qa = m.jnt_qposadr[m.joint("bottle_free").id]
        d.qpos[qa:qa + 7] = (*(self.pos - [0, 0, self.HOLD]), 1, 0, 0, 0)

    def start(self):
        import mujoco
        from water_bottle_robot.manipulation.handoff_scene import set_weld
        mujoco.mj_forward(self.m, self.d)
        set_weld(self.m, self.d, True)

    @property
    def hand_top_above_bottom(self):
        return self.HOLD + self.HAND_TOP

    def update(self, phase):
        from water_bottle_robot.manipulation.handoff_scene import set_weld
        d, t = self.d, self.d.time
        if self.state == "HOLDING" and phase == "TAKE":
            self.state, self.t_event = "RELEASING", t
        elif self.state == "RELEASING" and t - self.t_event >= self.t.release_delay:
            set_weld(self.m, d, False)
            self.state = "AWAY"
            self.move = (self.pos.copy(), self.pos + 0.10 * self.dir + [0, 0, -0.30], t, 1.2)
        if self.move is not None:
            a, b, t0, dur = self.move
            s = min(1.0, (t - t0) / dur)
            self.pos = a + (s * s * (3 - 2 * s)) * (b - a)
        tremor = np.array([self.t.tremor * math.sin(2 * math.pi * f * t + p) for f, p in zip(self.fr, self.ph)])
        d.mocap_pos[self.hand] = self.pos + (tremor if self.state != "AWAY" else 0)


def _detector(spec, radius, sc=None):
    if spec == "oracle":
        return "oracle"
    if spec == "collar":
        from water_bottle_robot.sim.pickup_scene import collar_detector_spec
        spec = collar_detector_spec(sc)
    from water_bottle_robot.perception.detection import make_detector
    return make_detector(spec, bottle_radius=radius)


def run_trial(t: Trial, video=None, verbose=False, cfg=None):
    import mujoco
    from water_bottle_robot.manipulation.handoff_controller import Result
    from water_bottle_robot.manipulation.pickup_task import PickupConfig, pickup
    from water_bottle_robot.sim.mujoco_robot import GRIPPER, HEAD, CameraSpec, SimStretch
    from water_bottle_robot.sim.pickup_scene import build_pickup_model, place_bottle
    from water_bottle_robot.perception.localizer import TrackerConfig

    sc = scene_for(t)
    # detectors FIRST (they crash if loaded after MuJoCo's EGL renderer)
    hd = _detector(t.head_detector, sc.bottle.radius, sc)
    gd = _detector(t.gripper_detector or t.head_detector, sc.bottle.radius, sc)
    for det in (hd, gd):
        if det != "oracle":
            det.detect(np.zeros((480, 640, 3), np.uint8))
    m, info = build_pickup_model(sc)
    d = mujoco.MjData(m)
    person = None
    if t.scenario == "handoff":
        person = HoldingPerson(m, d, t, np.random.default_rng(t.seed + 7))
    else:
        place_bottle(m, d, sc)
    # robot at the origin, turned to start_yaw
    q = m.jnt_qposadr[m.body_jntadr[m.body("base_link").id]]
    d.qpos[q + 3:q + 7] = (math.cos(t.start_yaw / 2), 0, 0, math.sin(t.start_yaw / 2))
    mujoco.mj_forward(m, d)
    if person is not None:
        person.start()
    for _ in range(200):                 # let the bottle settle on the table
        mujoco.mj_step(m, d)
    rng = np.random.default_rng(t.seed)
    cams = [CameraSpec(**{**HEAD, "detector": hd, "oracle_miss": t.oracle_miss}),
            CameraSpec(**{**GRIPPER, "detector": gd, "oracle_miss": t.oracle_miss})]
    robot = SimStretch(m, d, info["bottle_geoms"], cams, diameter=2 * sc.bottle.radius, rng=rng,
                       tracker_cfg=TrackerConfig(q=0.01 if person is None else 0.03), depth_mode=t.depth,
                       senses_holding=t.senses_holding, use_map=t.use_map)
    cfg = cfg or PickupConfig(scenario=t.scenario, bottle_height=sc.bottle.total_height,
                              hand_top_above_bottom=person.hand_top_above_bottom if person else None)
    res = Result()
    gen = pickup(robot, cfg, res)
    n_sub = max(1, int(round(CTRL_DT / m.opt.timestep)))
    table_geoms = {m.geom(i).id for i in range(m.ngeom) if m.geom(i).name.startswith("table")}
    if person is not None:          # touching the person counts like touching the table
        table_geoms |= {i for i in range(m.ngeom) if m.geom_bodyid[i] == m.body("person_hand").id}
    robot_bodies = _robot_bodies(m)
    hits, writer, frame_t = set(), None, 0.0
    if video:
        writer, vid = _video_open(video, m)
    wall0 = time.time()
    finished = False
    shown = 0
    dbg_t = 0.0
    try:
        while d.time < t.time_limit:
            robot.apply()
            if person is not None:
                person.update(res.phase)
            for _ in range(n_sub):
                mujoco.mj_step(m, d)
            robot.perceive()
            for i in range(d.ncon):
                c = d.contact[i]
                g1, g2 = c.geom1, c.geom2
                if (g1 in table_geoms and m.geom_bodyid[g2] in robot_bodies) or \
                   (g2 in table_geoms and m.geom_bodyid[g1] in robot_bodies):
                    hits.add(m.geom(g2 if g1 in table_geoms else g1).name or str(m.geom_bodyid[g2]))
            try:
                next(gen)
            except StopIteration:
                finished = True
                break
            if verbose and d.time >= dbg_t:
                dbg_t = d.time + 2.0
                v = robot.bottle()
                tb = _true_bottle_base(m, d, robot, sc)
                if v is not None:
                    err = (v.position - tb) * 100
                    srcs = {k: round(a, 1) for k, a in v.sources.items()}
                    meas = {c.spec.name: (c.last.method if c.last else None) for c in robot.cameras}
                    print(f"         est-true {np.round(err, 1)} cm  sigma {np.round(v.sigma * 100, 1)}  {srcs} {meas}")
            if verbose:
                while shown < len(res.log):
                    print(f"[{d.time:6.1f}s] {res.log[shown][0]} {res.log[shown][1]}", flush=True)
                    shown += 1
            if writer is not None and d.time >= frame_t:
                frame_t = d.time + 1 / 15
                _video_frame(writer, vid, m, d, robot, res)
    finally:
        if writer is not None:
            writer.release()
        robot.close()
    # outcome from the TRUE state
    b = d.xpos[m.body("bottle").id]
    grasp_site = _grasp_point(m, d)
    in_hand = float(np.linalg.norm((b + np.array([0, 0, 0.1]))[:2] - grasp_site[:2]))
    lifted = float(b[2] - (sc.table.height if sc.table else (0.3 if person else 0.0)))
    upright = float(np.degrees(np.arccos(np.clip(d.xmat[m.body("bottle").id].reshape(3, 3)[2, 2], -1, 1))))
    checks = {
        "finished": finished,
        "task_says_ok": bool(res.ok),
        "bottle_in_gripper": in_hand < 0.05,
        "bottle_lifted": lifted > 0.03,
        "no_table_contact": not hits,        # (table, or the person's hand in a handoff)
        "upright": upright < 20,
    }
    out = {"passed": all(checks.values()), "checks": checks, "reason": res.reason, "sim_time": round(d.time, 1),
           "wall_s": round(time.time() - wall0, 1), "attempts": sum(1 for n, _ in res.log if n in ("MISS", "REPLAN")) + 1,
           "table_hits": sorted(hits), "log": res.log, "trial": asdict(t)}
    if verbose:
        print(json.dumps({k: out[k] for k in ("passed", "checks", "reason", "sim_time", "wall_s", "attempts", "table_hits")}))
    return out


def _true_bottle_base(m, d, robot, sc):
    """The bottle's true axis midpoint in the base frame (what the estimate should be)."""
    b = d.xpos[m.body("bottle").id] + d.xmat[m.body("bottle").id].reshape(3, 3) @ np.array([0, 0, sc.bottle.total_height / 2])
    x, y, yaw = robot.base_pose()
    c, s_ = math.cos(yaw), math.sin(yaw)
    Rb = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]])
    return Rb.T @ (b - np.array([x, y, d.xpos[m.body("base_link").id][2]]))


def _robot_bodies(m):
    root = m.body("base_link").id
    out = set()
    for b in range(m.nbody):
        x = b
        while x not in (0, root):
            x = m.body_parentid[x]
        if x == root:
            out.add(b)
    return out


def _grasp_point(m, d):
    """Between the fingertips."""
    ids = [i for i in range(m.nbody) if "rubber" in m.body(i).name or "finger" in m.body(i).name]
    return np.mean([d.xpos[i] for i in ids], axis=0) if ids else d.xpos[m.body("link_grasp_center").id]


def _video_open(path, m):
    import cv2
    import mujoco
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 15, (1280, 720))
    r = mujoco.Renderer(m, 720, 1280)
    return w, r


def _video_frame(writer, r, m, d, robot, res):
    import cv2
    import mujoco
    cam = mujoco.MjvCamera()
    base = d.xpos[m.body("base_link").id]
    bt = d.xpos[m.body("bottle").id]
    cam.lookat[:] = (base + bt) / 2 + np.array([0, 0, 0.5])
    cam.distance = 2.6 + 0.5 * np.linalg.norm(bt[:2] - base[:2])
    cam.azimuth = math.degrees(math.atan2(bt[1] - base[1], bt[0] - base[0])) - 100
    cam.elevation = -28
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
    r.update_scene(d, cam, opt)
    frame = r.render()[:, :, ::-1].copy()
    # camera insets: what the robot sees, with its detections
    y = 10
    for c in robot.cameras:
        if c.last_bgr is None:
            continue
        img = c.last_bgr.copy()
        if c.last is not None:
            x1, y1, x2, y2 = (int(v) for v in c.last.box_raw)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3)
        img = np.ascontiguousarray(np.rot90(img, c.view_k))
        h = 200 if c.spec.name == "gripper" else 260
        img = cv2.resize(img, (int(img.shape[1] * h / img.shape[0]), h))
        x = 1280 - img.shape[1] - 10
        frame[y:y + h, x:x + img.shape[1]] = img
        cv2.putText(frame, c.spec.name, (x + 5, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y += h + 10
    v = robot.bottle()
    cv2.putText(frame, f"{res.phase}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (20, 20, 20), 3)
    if v is not None:
        cv2.putText(frame, f"bottle seen by {', '.join(sorted(k for k, a in v.sources.items() if a < 1))}  "
                           f"+-{100 * max(v.sigma[:2]):.1f} cm", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    cv2.putText(frame, f"t={d.time:5.1f}s", (20, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    writer.write(frame)


def main(argv=None):
    os.environ.setdefault("MUJOCO_GL", "egl")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--look", default="clear,tag")
    ap.add_argument("--detector", default="aruco:10@0.05", help="head camera detector spec (or 'oracle')")
    ap.add_argument("--gripper-detector", default="", help="gripper camera detector spec (default: same)")
    ap.add_argument("--depth", default="opaque", choices=["opaque", "clear"])
    ap.add_argument("--scenario", default="table", choices=["table", "handoff"])
    ap.add_argument("--any-side", action="store_true", help="table: the bottle at any edge (incl. the far side)")
    ap.add_argument("--no-holding-sense", action="store_true",
                    help="like our real gripper: the grasp is checked by vision only")
    ap.add_argument("--trials", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video")
    ap.add_argument("--out", default=os.path.expanduser("~/ros2_ws/artifacts/pickup/batch.json"))
    args = ap.parse_args(argv)
    if args.trials:
        rng = random.Random(args.seed)
        results = []
        for i in range(args.trials):
            t = random_trial(rng, args.seed * 1000 + i, args.look, args.detector, args.gripper_detector, args.depth,
                             not args.no_holding_sense, args.scenario, args.any_side)
            r = run_trial(t)
            results.append(r)
            bad = [k for k, v in r["checks"].items() if not v]
            print(f"trial {i:3d}: {'PASS' if r['passed'] else 'FAIL'} {r['sim_time']:6.1f}s sim {r['wall_s']:6.1f}s wall "
                  f"tries {r['attempts']} {bad} {r['reason']}", flush=True)
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1, default=str)
        n = sum(r["passed"] for r in results)
        print(f"\n{n}/{len(results)} passed  (details: {args.out})")
        return 0 if n == len(results) else 1
    t = random_trial(random.Random(args.seed), args.seed, args.look, args.detector, args.gripper_detector, args.depth,
                     not args.no_holding_sense, args.scenario, args.any_side)
    r = run_trial(t, video=args.video, verbose=True)
    return 0 if r["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
