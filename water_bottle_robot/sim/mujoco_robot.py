"""
The MuJoCo Stretch as a PickupRobot (manipulation/robot_api.py), with REAL
perception in the loop: it renders the head and gripper cameras, runs the same
CameraPipeline + detectors as the robot (perception/measure.py, detection.py),
and fuses them with the same BottleTracker (perception/localizer.py). The task
only ever sees the fused estimate, never the true bottle pose.

Joints use speed-limited trapezoidal setpoints with an integral term (as in
handoff_sim.SimRobot: the real robot's controllers hold position under load,
MuJoCo's bare position servos sag). The base runs a pose loop on the wheels.

Load detectors (YOLO/OpenVINO/ONNX) BEFORE creating a SimStretch: they crash if
loaded after MuJoCo's EGL renderer starts (a shared-library clash).
"""
import math
from dataclasses import dataclass
from typing import Optional

import mujoco
import numpy as np

from water_bottle_robot.manipulation.robot_api import BottleView, PickupRobot
from water_bottle_robot.perception.bottle_geometry import Intrinsics
from water_bottle_robot.perception.detection import CallableDetector
from water_bottle_robot.perception.localizer import BottleTracker, TrackerConfig, camera_to_fixed
from water_bottle_robot.perception.measure import CameraPipeline

CTRL_DT = 0.01


@dataclass
class CameraSpec:
    name: str                  # "head" | "gripper"
    mj_camera: str             # MuJoCo camera name
    width: int
    height: int
    rate: float                # Hz the detector runs at
    detector: object = None    # a perception.detection.Detector, or "oracle"
    up_shift: float = 0.0      # m: the detected feature -> the bottle's middle (see CameraPipeline)
    depth: bool = False        # also render depth (the D435i/D405 have it)
    oracle_noise_px: float = 1.0
    oracle_miss: float = 0.0   # chance an oracle detection is dropped


HEAD = dict(name="head", mj_camera="d435i_camera_rgb", width=1280, height=720, rate=5.0, depth=True)
GRIPPER = dict(name="gripper", mj_camera="d405_rgb", width=424, height=240, rate=10.0, depth=False)


class SimCamera:
    def __init__(self, robot, spec: CameraSpec, diameter, rng):
        self.r, self.spec, self.rng = robot, spec, rng
        m = robot.m
        self.cam = m.camera(spec.mj_camera).id
        self.renderer = mujoco.Renderer(m, spec.height, spec.width)
        # Depth by ray casting (mj_multiRay), not rendering: MuJoCo's depth render needs an OpenGL
        # extension this VM's EGL lacks (it returns one constant value everywhere).
        self.depth_stride = 4
        self.depth_renderer = None
        self.seg_renderer = None
        self._seg, self._oracle_k = None, 0
        det = spec.detector
        if det == "oracle":
            self.seg_renderer = mujoco.Renderer(m, spec.height, spec.width)
            self.seg_renderer.enable_segmentation_rendering()
        if det == "oracle":
            det = CallableDetector(self._oracle_boxes, "oracle")
        f = (spec.height / 2) / math.tan(math.radians(m.cam_fovy[self.cam]) / 2)
        self.K = Intrinsics(f, f, (spec.width - 1) / 2, (spec.height - 1) / 2, spec.width, spec.height)
        self.pipeline = CameraPipeline(spec.name, det, diameter=diameter, up_shift=spec.up_shift)
        self.next_t = 0.0
        self.last = None          # last Measurement
        self.last_bgr = None
        self.view_k = 0

    def pose(self):
        """Camera optical frame (ROS convention) in the world: R (3x3), t (3,)."""
        d = self.r.d
        R = d.cam_xmat[self.cam].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        return R, d.cam_xpos[self.cam].copy()

    def ray_depth(self, R, p):
        """Depth image (m, 0 = no return) at 1/depth_stride resolution, by ray casting, and its
        intrinsics. Rays that hit the bottle read 0.5 m deeper when it's 'clear' (a depth camera
        sees through clear plastic)."""
        s_, sp = self.depth_stride, self.spec
        vs, us = np.mgrid[0:sp.height:s_, 0:sp.width:s_]
        K = self.K
        dirs = np.stack([(us - K.cx) / K.fx, (vs - K.cy) / K.fy, np.ones(us.shape)], -1).reshape(-1, 3)
        vec = (dirs @ R.T).ravel()
        n = dirs.shape[0]
        gid = np.zeros(n, np.int32)
        dist = np.zeros(n, np.float64)
        mujoco.mj_multiRay(self.r.m, self.r.d, np.asarray(p, float).copy(), vec, None, 1, -1, gid, dist, n, 6.0)
        dist[(dist < 0) | (dist > 6.0)] = 0.0                     # (z = 1 in the camera: distance = depth)
        if self.r.depth_mode == "clear":
            dist[np.isin(gid, self.r.bottle_geoms) & (dist > 0)] += 0.5
        Ks = Intrinsics(K.fx / s_, K.fy / s_, K.cx / s_, K.cy / s_, us.shape[1], us.shape[0])
        return dist.reshape(us.shape).astype(np.float32), Ks

    def bottle_mask(self):
        seg = self._seg
        if seg is None:
            return None
        return np.isin(seg[..., 0], self.r.bottle_geoms) & (seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)

    def _oracle_boxes(self, img_upright):
        """Perfect detector + pixel noise: the bottle's true pixels (segmentation), boxed."""
        mask = self.bottle_mask()
        if mask is None or self.rng.random() < self.spec.oracle_miss:
            return []
        mask = np.rot90(mask, self._oracle_k) if self._oracle_k else mask
        ys, xs = np.nonzero(mask)
        if len(xs) < 12:
            return []
        n = self.spec.oracle_noise_px
        box = [xs.min() + self.rng.normal(0, n), ys.min() + self.rng.normal(0, n),
               xs.max() + 1 + self.rng.normal(0, n), ys.max() + 1 + self.rng.normal(0, n), 0.9]
        return [tuple(box)]

    def step(self, t, tracker):
        if t < self.next_t:
            return None
        self.next_t = t + 1.0 / self.spec.rate
        d = self.r.d
        self.renderer.update_scene(d, camera=self.cam)
        bgr = self.renderer.render()[:, :, ::-1].copy()
        self.last_bgr = bgr
        R, p = self.pose()
        up = R.T @ np.array([0.0, 0.0, 1.0])
        from water_bottle_robot.perception.views import quarter_turns_for_up
        self.view_k = quarter_turns_for_up(up) or 0
        if self.seg_renderer is not None:
            self.seg_renderer.update_scene(d, camera=self.cam)
            self._seg = self.seg_renderer.render()
            from water_bottle_robot.perception.views import quarter_turns_for_up
            self._oracle_k = quarter_turns_for_up(up) or 0
        depth = depth_small = None
        if self.spec.depth:
            depth_small, K_small = self.ray_depth(R, p)
            s_ = self.depth_stride
            depth = np.repeat(np.repeat(depth_small, s_, 0), s_, 1)[:self.spec.height, :self.spec.width]
        if depth_small is not None and self.r.map is not None:
            # obstacles for the base planner: everything but the bottle and the robot itself
            e = tracker.estimate(t)
            ignore = [tuple(e.position[:2])] if e is not None else []
            self.r.map.add_depth(depth_small, K_small, R, p, ignore=ignore, stride=2)
            self.r.clear_self_from_map()
        m = self.pipeline.process(bgr, self.K, up, depth=depth, stamp=t)
        self.last = m
        if m is None:
            return None
        z, C = camera_to_fixed(m.point, m.sigma, R, p)
        tracker.update(z, C, t, self.spec.name)
        self.meas = (getattr(self, "meas", []) + [(t, np.array(z, float))])[-60:]   # its own, unfused
        return m

    def close(self):
        for r in (self.renderer, self.depth_renderer, self.seg_renderer):
            if r is not None:
                r.close()


class SimStretch(PickupRobot):
    JOINTS = {"lift": "joint_lift", "wrist_yaw": "joint_wrist_yaw", "wrist_pitch": "joint_wrist_pitch",
              "wrist_roll": "joint_wrist_roll", "head_pan": "joint_head_pan", "head_tilt": "joint_head_tilt"}
    ACT = {"lift": "lift", "arm": "arm", "wrist_yaw": "wrist_yaw", "wrist_pitch": "wrist_pitch",
           "wrist_roll": "wrist_roll", "head_pan": "head_pan", "head_tilt": "head_tilt"}
    TOL = {"lift": 0.005, "arm": 0.005, "wrist_yaw": 0.03, "wrist_pitch": 0.03, "wrist_roll": 0.03,
           "head_pan": 0.03, "head_tilt": 0.03}
    ACCEL = {"lift": 0.2, "arm": 0.2, "wrist_yaw": 2.0, "wrist_pitch": 2.0, "wrist_roll": 2.0,
             "head_pan": 4.0, "head_tilt": 4.0}
    INTEGRAL = {"lift", "arm", "wrist_yaw", "wrist_pitch", "wrist_roll"}
    GRIPPER = {"open": 0.04, "closed": -0.02}
    dt = CTRL_DT

    def __init__(self, m, d, bottle_geoms, cameras, diameter, rng=None, tracker_cfg: Optional[TrackerConfig] = None,
                 depth_mode="opaque", senses_holding=True, use_map=True):
        self.m, self.d = m, d
        self.rng = rng or np.random.default_rng(0)
        self.bottle_geoms = list(bottle_geoms)
        self.act = {k: m.actuator(v).id for k, v in self.ACT.items()}
        self.sp, self.vel, self.target, self.speed = {}, {}, {}, {}
        self.bias = {k: 0.0 for k in self.act}
        self.grip_cmd = "closed"
        self.base = m.body("base_link").id
        self.base_goal = None        # ("turn", yaw) | ("drive", x0, y0, yaw0, dist)
        self.base_speed = 0.1
        self.slide = m.joint("joint_gripper_slide").qposadr[0]
        self.closed_empty = -0.011
        self.tracker = BottleTracker(tracker_cfg or TrackerConfig())
        self.depth_mode = depth_mode   # "opaque" (depth sees the bottle) | "clear" (sees through it)
        self.senses_holding = senses_holding   # False = like our real gripper: vision must check the grasp
        from water_bottle_robot.perception.occupancy import LocalMap
        self.map = LocalMap(size=8.0) if use_map else None
        self.cameras = [SimCamera(self, CameraSpec(**c) if isinstance(c, dict) else c, diameter, self.rng)
                        for c in cameras]
        self.log = []

    # ---------------- state ----------------
    def joint(self, name):
        d, m = self.d, self.m
        if name == "arm":
            return sum(d.qpos[m.joint(f"joint_arm_l{i}").qposadr[0]] for i in range(4))
        return float(d.qpos[m.joint(self.JOINTS[name]).qposadr[0]])

    def base_pose(self):
        R = self.d.xmat[self.base].reshape(3, 3)
        p = self.d.xpos[self.base]
        return float(p[0]), float(p[1]), math.atan2(R[1, 0], R[0, 0])

    def arm_effort(self):
        return float(self.d.actuator_force[self.act["arm"]])

    def lift_effort(self):
        return float(self.d.actuator_force[self.act["lift"]])

    def gripper_holding(self):
        return self.grip_cmd == "closed" and self.d.qpos[self.slide] > self.closed_empty + 0.005

    def gripper_opening(self):
        return float(self.d.qpos[self.slide])

    def bottle(self):
        e = self.tracker.estimate(self.d.time)
        if e is None:
            return None
        x, y, yaw = self.base_pose()
        c, s = math.cos(yaw), math.sin(yaw)
        Rb = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        pb = Rb.T @ (e.position - np.array([x, y, self.d.xpos[self.base][2]]))
        return BottleView(pb, Rb.T @ e.cov @ Rb, e.age, e.sources, e.n, e.generation)

    def forget_bottle(self):
        self.tracker.reset()

    def now(self):
        return float(self.d.time)

    def marker_cameras(self):
        from water_bottle_robot.perception.detection import ArucoDetector
        return tuple(c.spec.name for c in self.cameras if isinstance(c.spec.detector, ArucoDetector))

    def camera_points(self, camera, since):
        x, y, yaw = self.base_pose()
        c, s_ = math.cos(yaw), math.sin(yaw)
        Rb = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]])
        o = np.array([x, y, self.d.xpos[self.base][2]])
        return [Rb.T @ (z - o) for cam in self.cameras if cam.spec.name == camera
                for t, z in getattr(cam, "meas", []) if t > since]

    def obstacle_map(self):
        return self.map

    def clear_obstacle_map(self):
        if self.map is not None:
            self.map.clear()

    def clear_self_from_map(self):
        """The head camera sees the robot's own base, arm and gripper: erase them (whatever pose
        they're in: base disk + a capsule from the mast along the arm to past the gripper)."""
        bx, by, yaw = self.base_pose()
        c, s = math.cos(yaw), math.sin(yaw)
        self.map.clear_disk(bx, by, 0.36)
        gx, gy = -0.021, -0.415 - self.joint("arm") - 0.12           # grasp point + fingertips
        self.map.clear_capsule((bx + c * gx - s * (-0.1), by + s * gx + c * (-0.1)),
                               (bx + c * gx - s * gy, by + s * gx + c * gy), 0.14)

    def depth_model(self, depth, cam):
        """(kept for compatibility: the clear-plastic effect is applied in SimCamera.ray_depth)"""
        return depth

    # ---------------- commands ----------------
    def move(self, joint, target, speed):
        if joint == "arm":
            target = min(max(target, 0.0), 0.52)
        self.sp.setdefault(joint, self.joint(joint))
        self.vel.setdefault(joint, 0.0)
        self.target[joint], self.speed[joint] = float(target), float(speed)

    def set_gripper(self, opening):
        self.grip_cmd = opening
        self.d.ctrl[self.m.actuator("gripper").id] = self.GRIPPER[opening]

    drives_velocity = True

    def drive_velocity(self, v, w):
        self.base_goal = ("vel", float(v), float(w))

    def stop_base(self):
        if self.base_goal is not None and self.base_goal[0] == "vel":
            self.base_goal = None

    def scan_points(self, n=180, z=None, max_range=3.0, start=0.33):
        """A simulated base lidar: n rays in a horizontal plane at the laser's height, each starting
        `start` m out from it (past the robot's own body). Odom (x, y) of the hits."""
        import mujoco
        m, d = self.m, self.d
        o = d.xpos[m.body("laser").id].copy()
        if z is not None:
            o[2] = z
        x, y, yaw = self.base_pose()
        out = []
        geomid = np.zeros(1, np.int32)
        for k in range(n):
            a = yaw + 2 * math.pi * k / n
            u = np.array([math.cos(a), math.sin(a), 0.0])
            dist = mujoco.mj_ray(m, d, o + start * u, u, None, 1, -1, geomid)
            if 0 <= dist < max_range - start and geomid[0] not in self.bottle_geoms:
                p = o + (start + dist) * u
                out.append(p[:2])
        return np.asarray(out).reshape(-1, 2)

    def turn_base(self, angle, speed):
        x, y, yaw = self.base_pose()
        self.base_goal, self.base_speed = ("turn", yaw + angle), speed

    def translate_base(self, dx, speed):
        x, y, yaw = self.base_pose()
        self.base_goal, self.base_speed = ("drive", x, y, yaw, dx), speed

    def look_at(self, point_base, speed=1.5):
        """Pan/tilt so the head camera looks at a base-frame point (from the head's current
        geometry: pan axis and tilt axis positions)."""
        m, d = self.m, self.d
        x, y, yaw = self.base_pose()
        c, s = math.cos(yaw), math.sin(yaw)
        Rb = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        o = d.xpos[self.base]
        pan_axis = Rb.T @ (d.xanchor[m.joint("joint_head_pan").id] - o)
        tilt_axis = Rb.T @ (d.xanchor[m.joint("joint_head_tilt").id] - o)
        p = np.asarray(point_base, float)
        pan = math.atan2(p[1] - pan_axis[1], p[0] - pan_axis[0])
        horiz = math.hypot(p[0] - tilt_axis[0], p[1] - tilt_axis[1])
        tilt = math.atan2(p[2] - tilt_axis[2], horiz)
        lo, hi = m.jnt_range[m.joint("joint_head_pan").id]
        # the pan range is asymmetric: pick the equivalent angle inside it
        for cand in (pan, pan - 2 * math.pi, pan + 2 * math.pi):
            if lo <= cand <= hi:
                pan = cand
                break
        self.move("head_pan", pan, speed)
        self.move("head_tilt", max(-1.5, min(0.7, tilt)), speed)

    # ---------------- per tick ----------------
    def apply(self):
        for j, tgt in self.target.items():
            dist, a = tgt - self.sp[j], self.ACCEL[j]
            v_des = math.copysign(min(self.speed[j], math.sqrt(2 * a * abs(dist))), dist) if dist else 0.0
            dv = max(-a * CTRL_DT, min(a * CTRL_DT, v_des - self.vel[j]))
            self.vel[j] += dv
            new = self.sp[j] + self.vel[j] * CTRL_DT
            if (tgt - new) * dist <= 0:
                new, self.vel[j] = tgt, 0.0
            self.sp[j] = new
            if j in self.INTEGRAL and self.sp[j] == tgt:
                # removes steady-state sag only while HOLDING a position: integrating during a move
                # wound up and released as a jerk (arm overshot to 1.5x its commanded speed)
                lim_ = 0.03 if j == "arm" else 0.06
                err = self.sp[j] - self.joint(j)
                self.bias[j] = max(-lim_, min(lim_, self.bias[j] + 8.0 * err * CTRL_DT))
            self.d.ctrl[self.act[j]] = self.sp[j] + self.bias.get(j, 0.0)
        v = w = 0.0
        if self.base_goal is not None:
            x, y, yaw = self.base_pose()
            if self.base_goal[0] == "vel":
                v, w = self.base_goal[1], self.base_goal[2]
            elif self.base_goal[0] == "turn":
                err = (self.base_goal[1] - yaw + math.pi) % (2 * math.pi) - math.pi
                w = max(-self.base_speed, min(self.base_speed, 2.5 * err)) if abs(err) > 0.003 else 0.0
            else:
                _, x0, y0, yaw0, dist = self.base_goal
                done = (x - x0) * math.cos(yaw0) + (y - y0) * math.sin(yaw0)
                err = dist - done
                v = max(-self.base_speed, min(self.base_speed, 2.0 * err)) if abs(err) > 0.002 else 0.0
                yaw_err = (yaw0 - yaw + math.pi) % (2 * math.pi) - math.pi
                w = 3.0 * yaw_err
        from stretch_mujoco.utils import diff_drive_inv_kinematics
        wl, wr = diff_drive_inv_kinematics(v, w)
        self.d.ctrl[self.m.actuator("left_wheel_vel").id] = wl
        self.d.ctrl[self.m.actuator("right_wheel_vel").id] = wr

    def perceive(self):
        """Run the cameras due this tick; feeds the tracker."""
        for c in self.cameras:
            c.step(self.d.time, self.tracker)

    def _base_done(self):
        if self.base_goal is None or self.base_goal[0] == "vel":
            return True
        x, y, yaw = self.base_pose()
        dof = self.m.jnt_dofadr[self.m.body_jntadr[self.base]]
        speed = np.linalg.norm(self.d.qvel[dof:dof + 2])
        ang = abs(self.d.qvel[dof + 5])
        if self.base_goal[0] == "turn":
            err = abs((self.base_goal[1] - yaw + math.pi) % (2 * math.pi) - math.pi)
            return err < 0.01 and ang < 0.02
        _, x0, y0, yaw0, dist = self.base_goal
        done = (x - x0) * math.cos(yaw0) + (y - y0) * math.sin(yaw0)
        return abs(dist - done) < 0.005 and speed < 0.01

    def motion_done(self):
        for j, tgt in self.target.items():
            if abs(self.sp[j] - tgt) > 1e-9 or abs(self.joint(j) - tgt) > self.TOL[j]:
                return False
        return self._base_done()

    def wait_motion(self, timeout=20.0):
        t0, settle = self.d.time, 0
        while self.d.time - t0 < timeout:
            settle = settle + 1 if self.motion_done() else 0
            if settle >= 10:
                if self.base_goal is not None:
                    self.base_goal = None
                return True
            yield
        self.base_goal = None            # blocked / stuck: stop the base rather than keep pushing
        return False

    def wait_gripper(self, timeout=3.0):
        t0, still = self.d.time, 0
        dof = self.m.joint("joint_gripper_slide").dofadr[0]
        while self.d.time - t0 < timeout:
            still = still + 1 if (self.d.time - t0 > 0.15 and abs(self.d.qvel[dof]) < 0.003) else 0
            if still >= 10:
                return True
            yield
        return False

    def wait(self, seconds):
        t0 = self.d.time
        while self.d.time - t0 < seconds:
            yield

    def check_safety(self):
        pass

    def close(self):
        for c in self.cameras:
            c.close()
