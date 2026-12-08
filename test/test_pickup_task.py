"""The pickup task's logic against a small kinematic fake robot (no MuJoCo, runs in ~1 s).

The fake has the real Stretch geometry (Kinematics), a base that moves exactly, a
head camera that only sees the bottle when pointed at it, and a gripper that holds
the bottle only if it closes with the bottle where it should be.

    python3 -m pytest test/test_pickup_task.py -q
"""
import math

import numpy as np
import pytest

from water_bottle_robot.manipulation.handoff_controller import Kinematics, Limits, Result
from water_bottle_robot.manipulation.pickup_task import Ctx, PickupConfig, give, pickup, release_open, release_stow, scan
from water_bottle_robot.manipulation.robot_api import BottleView, PickupRobot

KIN, LIM = Kinematics(), Limits()


class FakeRobot(PickupRobot):
    dt = 0.05

    def __init__(self, bottle_world, bias=(0, 0, 0), bias_until_grasp=0, senses=True, visible=True,
                 head_fov=0.5, slips=False):
        self.pose = np.zeros(3)                      # x, y, yaw in odom
        self.j = {"lift": 0.2, "arm": 0.0, "wrist_yaw": 3.14, "wrist_pitch": -0.4, "wrist_roll": 0.0,
                  "head_pan": 0.0, "head_tilt": -0.3}
        self.targets = {}
        self.bottle_w = np.array(bottle_world, float)
        self.bias, self.bias_until = np.array(bias, float), bias_until_grasp
        self.grasps = 0
        self.holding = False
        self.grip = "closed"
        self.senses_holding = senses
        self.visible, self.head_fov, self.slips = visible, head_fov, slips
        self.t = 0.0
        self.seen_t = {}
        self.base_moves = []
        self.gen = 0

    # --- kinematics ---
    def _R(self):
        c, s = math.cos(self.pose[2]), math.sin(self.pose[2])
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])

    def to_base(self, pw):
        return self._R().T @ (np.asarray(pw) - np.array([self.pose[0], self.pose[1], 0]))

    def grasp_point_base(self):
        return np.array([KIN.gx, KIN.gy0 - self.j["arm"], self.j["lift"] + KIN.gz0])

    def _update_seen(self):
        if not self.visible:
            return
        pb = self.to_base(self.bottle_w)
        ang = math.atan2(pb[1], pb[0])
        d = (ang - self.j["head_pan"] + math.pi) % (2 * math.pi) - math.pi
        if abs(d) < self.head_fov and np.linalg.norm(pb[:2]) < 3.5 and not getattr(self, "head_blind", False):
            self.seen_t["head"] = self.t
            self.hits = getattr(self, "hits", 0) + 1          # measurements, like the tracker's n
            # the head's own measurement: with the fingers closed around the bottle they hide part
            # of the band, which biases the width-based distance and the height (seen on the robot)
            z = pb + np.random.default_rng(int(self.t * 1000)).normal(0, 0.004, 3)
            if self.grasps < self.bias_until:
                z = z + self.bias
            if self.grip == "closed" and self.grasps and np.linalg.norm(pb[:2] - self.grasp_point_base()[:2]) < 0.1:
                z = z + np.asarray(getattr(self, "gripped_head_bias", (0.0, 0.0, 0.0)))
            self.meas = getattr(self, "meas", []) + [(self.t, z)]
        if self.j["wrist_yaw"] < 0.3 and self.j["arm"] > 0.05 and not getattr(self, "gripper_cam_off", False):
            gp = self.grasp_point_base()
            if np.linalg.norm(pb[:2] - gp[:2]) < 0.4:
                self.seen_t["gripper"] = self.t
                self.hits = getattr(self, "hits", 0) + 1
                self.gmeas = getattr(self, "gmeas", []) + [(self.t, pb + (self.bias if self.grasps < self.bias_until else 0.0))]

    # --- PickupRobot ---
    def now(self):
        return self.t

    def camera_points(self, camera, since):
        buf = getattr(self, "meas" if camera == "head" else "gmeas", [])
        return [z for t, z in buf if t > since]

    def camera_frame_age(self, camera):
        return getattr(self, "frame_age", {}).get(camera)

    def scan_points(self):
        """A lidar: the obstacle points (odom N x 2) given as `lidar` (none = no lidar)."""
        pts = getattr(self, "lidar", None)
        return None if pts is None else np.asarray(pts, float)

    def arm_effort(self):
        """Arm motor effort (pct): a little jitter; a person pulling on the held bottle after tug_at
        (seconds of robot time) makes it drop by 12."""
        tug_at = getattr(self, "tug_at", None)
        pulled = tug_at is not None and self.t >= tug_at and self.holding
        return 0.5 * math.sin(self.t * 37.0) - (12.0 if pulled else 0.0)

    def gripper_effort(self):
        if not getattr(self, "reports_effort", True):
            return None
        if self.grip != "closed":
            return 1.0
        return 30.0 if self.holding else 6.0

    def joint(self, name):
        return self.j[name]

    def move(self, joint, target, speed):
        self.targets[joint] = float(target)
        if joint == "head_pan":
            self.pan_speed = float(speed)        # the head pans at its commanded speed (sweeps)

    def set_gripper(self, opening):
        self.grip = opening
        if opening == "open":
            self.holding = False
        elif self.j["arm"] < 0.05:          # closing with the arm in (folding up to drive): not a grasp
            self.holding = False
        else:
            pb = self.to_base(self.bottle_w)
            axis_expected = self.grasp_point_base() + np.array([0, LIM.grasp_depth, 0])
            ok = np.linalg.norm(pb[:2] - axis_expected[:2]) < 0.025
            self.grasps += 1
            self.holding = ok
            self.held_offset = pb - axis_expected          # the bottle keeps its place in the fingers

    def gripper_holding(self):
        return self.holding and self.grip == "closed"

    def turn_base(self, angle, speed):
        self.base_moves.append(("turn", angle))
        self.pose[2] += angle

    def translate_base(self, dx, speed):
        self.base_moves.append(("drive", dx))
        self.pose[0] += dx * math.cos(self.pose[2])
        self.pose[1] += dx * math.sin(self.pose[2])

    def base_pose(self):
        return tuple(self.pose)

    drives_velocity = True
    vel = (0.0, 0.0)
    velocity_drives = 0          # how many velocity drives were started (smooth paths)

    def drive_velocity(self, v, w):
        if self.vel == (0.0, 0.0) and not getattr(self, "_driving", False):
            self.velocity_drives += 1
        self._driving = True
        self.vel = (float(v), float(w))

    def stop_base(self):
        self.vel, self._driving = (0.0, 0.0), False

    def look_at(self, point_base, speed=1.0):
        self.targets["head_pan"] = math.atan2(point_base[1], point_base[0])
        self.pan_speed = None

    def bottle(self):
        if not self.seen_t:
            return None
        age = self.t - max(self.seen_t.values())
        if age > 3.0:
            return None
        bias = self.bias if self.grasps < self.bias_until else np.zeros(3)
        pb = self.to_base(self.bottle_w) + bias
        sig = 0.008 if (self.t - self.seen_t.get("gripper", -9)) < 0.6 else 0.03
        return BottleView(pb, np.eye(3) * sig ** 2, age, {k: self.t - v for k, v in self.seen_t.items()},
                          max(1, getattr(self, "hits", 0)), self.gen)

    def forget_bottle(self):
        self.seen_t = {}
        self.hits = 0
        self.gen += 1

    def _step(self):
        self.trace = getattr(self, "trace", []) + [tuple(self.pose)]
        self.trace_pans = getattr(self, "trace_pans", []) + [self.j["head_pan"]]
        self.t += self.dt
        v, w = self.vel
        self.pose[0] += v * self.dt * math.cos(self.pose[2])
        self.pose[1] += v * self.dt * math.sin(self.pose[2])
        self.pose[2] += w * self.dt
        for k, v in self.targets.items():
            sp = getattr(self, "pan_speed", None) if k == "head_pan" else None
            if sp:
                step = sp * self.dt
                self.j[k] += max(-step, min(step, v - self.j[k]))
            else:
                self.j[k] = v
        if self.holding:
            # the bottle moves with the gripper (it's in it)
            if self.slips and self.j["lift"] > 0:
                self.holding = False
            else:
                held = self.grasp_point_base() + np.array([0, LIM.grasp_depth, 0]) + self.held_offset
                self.bottle_w = self._R() @ held + np.array([self.pose[0], self.pose[1], 0])
        self._update_seen()

    def _waitgen(self, ticks):
        for _ in range(ticks):
            self._step()
            yield

    def wait_motion(self, timeout=15.0):
        yield from self._waitgen(3)
        return True

    def wait_gripper(self, timeout=3.0):
        yield from self._waitgen(3)
        return True

    def wait(self, seconds):
        yield from self._waitgen(max(1, int(seconds / self.dt)))


def run(robot, **cfg):
    res = Result()
    gen = pickup(robot, PickupConfig(bottle_height=0.27, **cfg), res)
    for i, _ in enumerate(gen):
        robot._step()
        assert i < 20000, res.log[-10:]
    return res


# anywhere around the robot, at table height: in front, to the sides, behind
AROUND = [(1.2, 0.3), (1.0, -0.5), (0.7, 0.7), (-1.2, 0.2), (-0.6, -1.1), (0.2, 1.4), (-1.0, 1.0), (0.1, -1.5)]
@pytest.mark.parametrize("xy", AROUND)
def test_finds_and_picks_up_the_bottle_anywhere_around(xy):
    r = FakeRobot((xy[0], xy[1], 0.88))
    res = run(r)
    assert res.ok, res.log
    assert r.holding
    names = [n for n, _ in res.log]
    assert names.index("SCAN") < names.index("FIX") < names.index("PARK") < names.index("REACH") \
        < names.index("GRASP")
    assert names.count("SCAN") == 1
    assert names.index("PARK") > names.index("FOUND") and not any(n == "SEARCH_TURN" for n in names)


def test_the_scan_never_turns_the_base_and_covers_the_whole_circle():
    r = FakeRobot((1.0, 0.2, 0.88), visible=False, head_fov=0.36)     # the real camera's half-width
    covered = set()
    res = Result()
    ctx = Ctx(r, PickupConfig(), res)
    gen = scan(ctx)
    try:
        while True:
            next(gen)
            r._step()
            for k in range(-180, 180, 2):          # which directions the camera saw this step
                if abs((math.radians(k) - r.j["head_pan"] + math.pi) % (2 * math.pi) - math.pi) < r.head_fov:
                    covered.add(k)
    except StopIteration as e:
        assert e.value is None
    assert len(covered) == 180, sorted(set(range(-180, 180, 2)) - covered)
    assert r.base_moves == [] and r.velocity_drives == 0
    assert min(r.trace_pans) >= -4.04 and max(r.trace_pans) <= 1.73


def test_needs_no_base_move_when_already_on_the_arm_line():
    r = FakeRobot((KIN.gx, KIN.gy0 - 0.30 + LIM.grasp_depth, 0.88))
    res = run(r)
    assert res.ok and r.base_moves == [] and r.velocity_drives == 0, res.log


def test_a_missed_first_grasp_is_retried_without_scanning_again():
    # the first approach is aimed 4 cm short (a bad estimate); after the miss it's right
    r = FakeRobot((1.0, 0.2, 0.88), bias=(0, 0.04, 0), bias_until_grasp=1)
    res = run(r)
    assert res.ok, res.log
    names = [n for n, _ in res.log]
    assert names.count("MISS") == 1 and r.grasps >= 2
    assert names.count("SCAN") == 1                    # the bottle didn't move: no new search


def test_vision_checks_the_grasp_when_the_gripper_cant_tell():
    r = FakeRobot((1.0, 0.2, 0.88), senses=False)
    res = run(r)
    assert res.ok
    assert any(n == "VERIFY" and "head: rose" in s for n, s in res.log)


def test_grasp_check_survives_the_fingers_biasing_the_head():
    # the real robot's failure: once gripped, the head saw the bottle ~5 cm off and 4.5 cm LOWER
    # (fingers hiding part of the band). Comparing the head with itself before/after the lift
    # cancels that; the old check (head vs the fused estimate before closing) failed every grasp
    r = FakeRobot((1.0, 0.2, 0.88), senses=False)
    r.gripped_head_bias = (0.04, 0.03, -0.045)
    r.reports_effort = False
    res = run(r)
    assert res.ok, res.log[-5:]
    assert not any(n == "MISS" for n, _ in res.log)


def test_gripper_effort_decides_when_the_head_cant_see():
    r = FakeRobot((1.0, 0.2, 0.88), senses=False)
    gen_ok = run_with_blind_verify(r)
    assert gen_ok.ok and any(n == "VERIFY" and "effort 30.0 vs 6.0" in s for n, s in gen_ok.log)
    # low effort only proves a miss once it's been checked on the robot (an empty close stalls too)
    r2 = FakeRobot((1.0, 0.2, 0.88), senses=False, slips=True)
    res2 = run_with_blind_verify(r2)
    assert any(n == "UNVERIFIED" for n, s in res2.log) and not any(n == "MISS" for n, s in res2.log)
    r3 = FakeRobot((1.0, 0.2, 0.88), senses=False, slips=True)
    res3 = run_with_blind_verify(r3, PickupConfig(bottle_height=0.27, grip_effort_rejects=True))
    assert not res3.ok and any(n == "MISS" and "gripper effort" in s for n, s in res3.log)


def run_with_blind_verify(r, cfg=None):
    """Run a pickup where the head camera sees nothing during the grasp check."""
    res = Result()
    gen = pickup(r, cfg or PickupConfig(bottle_height=0.27), res)
    for i, _ in enumerate(gen):
        r.head_blind = res.phase == "GRASP"
        r._step()
        assert i < 20000
    return res


def test_vision_catches_a_grasp_that_didnt_hold():
    r = FakeRobot((1.0, 0.2, 0.88), senses=False, slips=True)
    res = run(r)
    assert not res.ok
    assert any(n == "MISS" and "head camera says" in s for n, s in res.log)


def test_gives_up_cleanly_when_there_is_no_bottle():
    r = FakeRobot((1.0, 0.2, 0.88), visible=False)
    res = run(r)
    assert not res.ok and "didn't find" in res.reason and "on a table" in res.reason
    assert r.j["arm"] == 0.0 and r.grasps == 0
    assert r.base_moves == [] and r.velocity_drives == 0     # the scan never moves the base
    assert "RESCAN" in [n for n, _ in res.log]


def test_a_bottle_beyond_scan_range_is_outside_the_assumptions():
    r = FakeRobot((2.9, 0.4, 0.88))
    res = run(r)
    assert not res.ok and "within 2.8 m" in res.reason
    assert r.base_moves == [] and r.velocity_drives == 0


@pytest.mark.parametrize("stage, moved_arm", [("search", False), ("place", False), ("reach", True)])
def test_stop_after_a_stage(stage, moved_arm):
    r = FakeRobot((1.0, 0.2, 0.88))
    res = run(r, stop_after=stage)
    assert res.ok and "stopped after" in res.reason and r.grasps == 0
    assert r.j["arm"] == 0.0


def test_handoff_grasps_above_the_hand_and_waits_for_the_release():
    r = FakeRobot((1.1, -0.3, 0.88))
    res = run(r, scenario="handoff", hand_top_above_bottom=0.09)
    names = [n for n, _ in res.log]
    assert res.ok and "TAKE" in names and "LIFT" not in names
    # grasp height = the bottle's bottom (mid - H/2) + hand top + 7 cm clearance
    prepare = [s for n, s in res.log if n == "PREPARE"][-1]
    lift = float(prepare.split()[-1])
    assert lift + KIN.gz0 == pytest.approx(0.88 - 0.27 / 2 + 0.09 + 0.07, abs=0.02)


def _wall(x0, y0, x1, y1, n=60):
    return np.stack([np.linspace(x0, x1, n), np.linspace(y0, y1, n)], 1)


def test_parks_on_a_way_the_lidar_shows_clear():
    # a box on the floor on the left of the way there: it takes a way around it
    r = FakeRobot((1.8, 0.0, 0.88))
    box = np.array([(x, y) for x in np.linspace(0.5, 0.6, 4) for y in np.linspace(0.0, 0.3, 8)])
    r.lidar = box
    res = run(r)
    assert res.ok, res.log
    from water_bottle_robot.perception.occupancy import FOOTPRINT
    from water_bottle_robot.manipulation.base_path import _box_has
    assert not any(_box_has(box, FOOTPRINT, x, y, yaw, 0.0) for x, y, yaw in r.trace), "drove through the box"


def test_no_clear_place_beside_the_table_fails_cleanly():
    # the lidar sees something all along the near side of the table: nowhere to park
    r = FakeRobot((1.4, 0.0, 0.88))
    r.lidar = np.concatenate([_wall(0.9, -1.5, 0.9, 1.5), _wall(0.5, -1.5, 0.5, 1.5)])
    res = run(r)
    assert not res.ok and "no clear place beside the table" in res.reason, res.log[-3:]
    assert r.velocity_drives == 0 and r.j["arm"] == 0.0


def test_waits_for_a_person_next_to_the_base_to_step_away():
    # robot 3061, 2026-12-08: something right beside the base blocked every way to the table (most
    # likely someone's legs); it gave up at once. Now it waits, says where, and goes once it's clear
    r = FakeRobot((1.4, 0.0, 0.88))
    legs = np.array([(x, y) for x in (0.22, 0.28) for y in np.linspace(-0.4, 0.4, 12)])   # right in front
    r.lidar = legs
    res = Result()
    for _ in pickup(r, PickupConfig(bottle_height=0.27), res):
        r._step()
        if any(n == "BLOCKED" for n, _ in res.log):
            r.lidar = None                                                   # stepped away
    assert res.ok, res.log
    blocked = [s for n, s in res.log if n == "BLOCKED"]
    assert len(blocked) == 1 and "in front" in blocked[0], blocked


def test_parks_beside_a_table_it_maps_with_one_smooth_curve():
    """The table's edge comes from the head's map (here turned 20 deg from the robot's heading):
    the base parks alongside it, out of the table, the bottle on the arm's line."""
    from water_bottle_robot.perception.occupancy import FOOTPRINT, LocalMap
    import sys
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from test_perception import _table_points
    a = math.radians(20)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    c = np.array([1.75, 0.3])
    pts = _table_points(0.0, 0.0, 0.8, 2.0, 0.74)          # near edge 0.4 m in front of its center
    pts[:, :2] = pts[:, :2] @ R.T + c
    b = c + R @ np.array([-0.4 + 0.10, 0.2])               # 10 cm in from the near edge
    grid = LocalMap(center=(1.0, 0.0))
    grid.add_points(pts, ignore=[tuple(b)])
    r = FakeRobot((b[0], b[1], 0.88))
    r.obstacle_map = lambda: grid
    res = run(r)
    assert res.ok, res.log[-6:]
    edge = [s for n, s in res.log if n == "EDGE"][0]
    depth = int(edge.split(" cm in front")[0].split()[-1])
    facing = int(edge.split("facing ")[1].split()[0])
    assert 8 <= depth <= 12 and abs(facing + 160) <= 3, edge
    names = [n for n, _ in res.log]
    assert "PATH" in names and r.velocity_drives >= 1 and not [m for m in r.base_moves if m[0] == "drive"]
    x, y, yaw = r.pose
    n = R @ np.array([-1.0, 0.0])
    edge_pt = c + R @ np.array([-0.4, 0.0])
    corners = [np.array([x, y]) + np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]) @ (u, v)
               for u in FOOTPRINT[:2] for v in FOOTPRINT[2:]]
    assert min((q - edge_pt) @ n for q in corners) > 0.05      # out of the table
    assert abs(((yaw - (a + math.pi / 2)) + math.pi) % math.pi) < math.radians(4) or \
        abs(((yaw - (a + math.pi / 2)) + math.pi) % math.pi - math.pi) < math.radians(4)   # along the edge


class WristLog(FakeRobot):
    """Records the arm's extension at every step where the wrist yaw moved."""
    def _step(self):
        arm0, yaw0 = self.j["arm"], self.j["wrist_yaw"]
        super()._step()
        if abs(self.j["wrist_yaw"] - yaw0) > 1e-6:
            self.swings = getattr(self, "swings", []) + [min(arm0, self.j["arm"])]


@pytest.mark.parametrize("stop", [None, "reach"])
def test_the_wrist_only_swings_with_the_arm_out(stop):
    # at arm 0 the gripper's swing hits the lift's rail (real robot): every fold and unfold,
    # including the travel pose at the start and the unfold before the reach, has the arm out
    r = WristLog((1.4, 0.8, 0.88))
    res = run(r, stop_after=stop)
    assert res.ok, res.log[-6:]
    assert r.swings and min(r.swings) >= 0.089, r.swings


def test_the_wrist_swings_once_at_most_and_stays_straight():
    # the travel pose keeps the wrist straight: a run that starts folded (Hello Robot's stow) swings
    # it out once, with the arm out; one that starts straight never swings it
    r = WristLog((1.4, 0.8, 0.88))
    res = run(r)
    assert res.ok and len(r.swings) <= 2, r.swings      # one swing (2 steps at most in the fake)
    r2 = WristLog((1.4, 0.8, 0.88))
    r2.j["wrist_yaw"] = 0.0
    res2 = run(r2)
    assert res2.ok and not getattr(r2, "swings", []), r2.swings


def test_a_bottle_remembered_from_an_earlier_run_doesnt_skip_the_search():
    # robot 3061: the localizer still held a false sighting from the previous run, so the full run
    # went straight to placing the base. Now the run forgets it and must see the bottle itself.
    r = FakeRobot((1.0, 0.2, 0.88))
    r.seen_t["head"], r.hits = 0.0, 10                 # "seen" before this run started
    forgot = []
    orig = r.forget_bottle
    r.forget_bottle = lambda: (forgot.append(r.t), orig())
    res = run(r)
    assert res.ok and forgot and forgot[0] == 0.0


def test_a_sighting_on_the_robot_itself_is_never_the_bottle():
    r = FakeRobot((-0.08, 0.0, 0.90))                  # where the real robot "found" it: its own mast
    res = run(r)
    assert not res.ok and "didn't find" in res.reason
    assert not any(n in ("PARK", "PATH") for n, _ in res.log)


def _drive(robot, gen, res):
    for i, _ in enumerate(gen):
        robot._step()
        assert i < 5000, res.log[-10:]
    return res


def test_release_opens_in_place_then_stows():
    r = FakeRobot((1.0, 0.2, 0.88))
    res = run(r)
    assert res.ok and r.holding
    cfg = PickupConfig(bottle_height=0.27)
    joints = {j: r.joint(j) for j in ("lift", "arm", "wrist_yaw")}
    base = r.base_pose()
    res = Result()
    _drive(r, release_open(r, cfg, res), res)
    assert res.ok and r.grip == "open"
    assert not r.gripper_holding()
    # opening moves nothing else: the person holds the bottle where it is
    assert all(abs(r.joint(j) - v) < 1e-6 for j, v in joints.items())
    assert np.allclose(r.base_pose(), base)
    res = Result()
    _drive(r, release_stow(r, cfg, res), res)
    assert res.ok
    assert r.joint("arm") < 0.02 and abs(r.joint("wrist_yaw")) < 0.05
    assert r.grip == "closed"
    assert np.allclose(r.base_pose(), base)


def test_pickup_then_hands_over_when_someone_pulls():
    r = FakeRobot((1.0, 0.2, 0.88))
    r.tug_at = 1e9                       # set once it holds the bottle out (below)
    res = Result()
    gen = pickup(r, PickupConfig(bottle_height=0.27, handover=True), res)
    for i, _ in enumerate(gen):
        r._step()
        if res.phase == "HANDOVER" and r.tug_at > r.t + 100:
            r.tug_at = r.t + 4.0             # someone takes it a few seconds after it's held out
        assert i < 30000, res.log[-10:]
    assert res.ok, res.log
    names = [n for n, _ in res.log]
    assert names.index("CARRY") < names.index("HANDOVER") < names.index("TUG_ARMED") < names.index("RELEASE")
    assert not r.holding and r.grip == "closed"          # let go, then closed the empty gripper with the arm in
    assert r.joint("arm") < 0.02
    rel = res.log[names.index("RELEASE")]
    assert rel                                            # released only after the pull, not on noise
    assert r.t >= r.tug_at


def test_handover_keeps_the_bottle_if_nobody_takes_it():
    r = FakeRobot((1.0, 0.2, 0.88))
    res = run(r, handover=True, handover_timeout=3.0)
    assert not res.ok and "nobody took" in res.reason
    assert r.gripper_holding()                            # never dropped it
    assert r.joint("arm") < 0.02
    assert "RELEASE" not in [n for n, _ in res.log]


class OccludedRobot(FakeRobot):
    """Robot 3061: within ~0.95 m the stowed gripper is between the head and the bottle, so the
    head stops seeing it exactly when the base reaches the grasp pose. The gripper camera sees it
    once the arm is out (FakeRobot's rule)."""

    def _update_seen(self):
        pb = self.to_base(self.bottle_w)
        self.head_blind = bool(np.hypot(pb[0], pb[1]) < 0.95)
        super()._update_seen()


class HeadBiasRobot(FakeRobot):
    """Robot 3061: close up, the gripper hides part of the band from the head, and the head's
    estimate slides (8 cm to the side, 9 cm low) unless the gripper camera sees the bottle."""

    def bottle(self):
        v = super().bottle()
        if v is None:
            return v
        if np.hypot(v.position[0], v.position[1]) < 0.95 and not v.seen_by("gripper"):
            v.position = v.position + np.array([0.08, 0.0, -0.09])
        return v


@pytest.mark.parametrize("xy", [(1.0, -0.9), (1.3, 0.3), (0.8, 0.6)])
def test_the_head_losing_the_bottle_at_the_grasp_pose_doesnt_stop_the_pickup(xy):
    r = OccludedRobot((xy[0], xy[1], 0.88))
    res = run(r)
    assert res.ok and r.holding, res.log
    assert any(n == "LOOK" and "keeping the spot" in s for n, s in res.log)
    assert [n for n, _ in res.log].count("SCAN") == 1


def test_a_head_estimate_that_slides_close_up_doesnt_derail_the_reach():
    r = HeadBiasRobot((1.0, -0.9, 0.88))
    res = run(r)
    assert res.ok and r.holding, res.log
    assert not any("off the arm's line" in s for _, s in res.log), res.log


def test_grasps_at_the_fixed_spot_when_the_gripper_camera_doesnt_see_it():
    # robot 3061, 2026-12-08: the head fixed the spot, the base parked on it, the gripper camera
    # never saw the bottle: it re-parked four times without ever grasping. It now grasps at the
    # fixed spot (the grasp check catches a miss) instead of re-parking.
    r = OccludedRobot((1.0, -0.9, 0.88))
    r.gripper_cam_off = True
    res = run(r)
    assert res.ok and r.holding, res.log
    names = [n for n, _ in res.log]
    assert "FINAL_BLIND" in names and "REPARK" not in names, res.log


def test_a_bottle_taken_away_fails_after_the_grasp_attempts_without_looping():
    r = OccludedRobot((1.0, -0.9, 0.88))
    res = Result()
    gen = pickup(r, PickupConfig(bottle_height=0.27), res)
    for i, _ in enumerate(gen):
        r._step()
        if any(n == "LOOK" for n, _ in res.log):
            r.visible = False                 # gone: neither camera will see it
            r.bottle_w = np.array([5.0, 5.0, 0.88])
        assert i < 30000
    assert not res.ok and not r.holding, res.log
    assert "attempts" in res.reason and "REPARK" not in [n for n, _ in res.log], res.log


def test_off_the_arm_line_re_parks_without_using_up_a_grasp():
    # someone nudges the bottle 9 cm along the table after the robot parked: the gripper camera
    # sees it off the arm's line, and the robot parks again at the new spot (no new search, and
    # that doesn't count as a grasp attempt)
    r = FakeRobot((1.2, -0.4, 0.88))
    res = Result()
    gen = pickup(r, PickupConfig(bottle_height=0.27), res)
    nudged = False
    for i, _ in enumerate(gen):
        r._step()
        if res.phase == "PREPARE" and not nudged:
            nudged = True
            _, _, yaw = r.pose
            r.bottle_w = r.bottle_w + 0.09 * np.array([math.cos(yaw), math.sin(yaw), 0.0])   # along the base's x
        assert i < 30000
    assert res.ok and r.holding, res.log
    names = [n for n, _ in res.log]
    assert "REPARK" in names and names.count("SCAN") == 1 and r.grasps == 1, res.log


def test_handoff_with_carry_ends_in_the_travel_pose():
    """--scenario handoff --carry (the fountain trip): after taking the bottle from the hand, fold
    into the travel pose to drive with it. Without --carry it stays where it took it (unchanged)."""
    r = FakeRobot((1.1, -0.3, 0.88))
    res = run(r, scenario="handoff", hand_top_above_bottom=0.09, carry=True)
    names = [n for n, _ in res.log]
    assert res.ok and "TAKE" in names and "CARRY" in names
    assert r.gripper_holding() and r.joint("arm") < 0.02
    r2 = FakeRobot((1.1, -0.3, 0.88))
    res2 = run(r2, scenario="handoff", hand_top_above_bottom=0.09)
    assert res2.ok and "CARRY" not in [n for n, _ in res2.log]


def test_give_hands_over_a_carried_bottle_on_a_pull():
    r = FakeRobot((1.0, 0.2, 0.88))
    assert run(r).ok and r.holding                     # picked up and carried (travel pose)
    base = r.base_pose()
    r.tug_at = 1e9
    res = Result()
    gen = give(r, PickupConfig(bottle_height=0.27), res)
    for i, _ in enumerate(gen):
        r._step()
        if res.phase == "HANDOVER" and r.tug_at > r.t + 100:
            r.tug_at = r.t + 3.0
        assert i < 30000, res.log[-10:]
    assert res.ok, res.log
    assert not r.holding and r.joint("arm") < 0.02
    assert np.allclose(r.base_pose(), base)            # never moves the base


def test_give_keeps_the_bottle_if_nobody_takes_it():
    r = FakeRobot((1.0, 0.2, 0.88))
    assert run(r).ok
    res = Result()
    _drive(r, give(r, PickupConfig(bottle_height=0.27, handover_timeout=3.0), res), res)
    assert not res.ok and "nobody took" in res.reason
    assert r.gripper_holding() and r.joint("arm") < 0.02


def test_strict_grasp_retries_then_aborts_when_it_cant_confirm():
    # senses off, head blind during the check, effort won't reject (default): normally this goes on
    # "as if held". With grasp_if_unsure False it must treat each as a MISS, retry, then abort --
    # so the full trip never drives to the fountain empty-handed.
    r = FakeRobot((1.0, 0.2, 0.88), senses=False, slips=True)
    res = run_with_blind_verify(r, PickupConfig(bottle_height=0.27, grasp_if_unsure=False))
    assert not res.ok
    assert "no grasp after" in res.reason
    assert any(n == "MISS" for n, _ in res.log)                 # it did retry
    assert not any(n == "UNVERIFIED" for n, _ in res.log)       # never "went on as if held"


def test_loose_grasp_is_still_the_default():
    # the default (grasp_if_unsure True) keeps the old behaviour: unconfirmed -> go on as if held
    r = FakeRobot((1.0, 0.2, 0.88), senses=False, slips=True)
    res = run_with_blind_verify(r)
    assert res.ok and any(n == "UNVERIFIED" for n, _ in res.log)


class StepLog(FakeRobot):
    """Records (phase, lift, head pan) at every step (some steps happen inside the fake's waits)."""
    res = None

    def _step(self):
        super()._step()
        self.steps = getattr(self, "steps", []) + [(self.res.phase if self.res else "", self.j["lift"],
                                                   self.j["head_pan"])]


def test_the_arm_folds_into_the_travel_pose_while_the_head_scans():
    # the scan only needs the head: the lift and arm move at the same time instead of first
    r = StepLog((1.2, 0.3, 0.88))
    r.res = res = Result()
    for i, _ in enumerate(pickup(r, PickupConfig(bottle_height=0.27), res)):
        r._step()
        assert i < 20000
    assert res.ok, res.log
    scan = [(lift, pan) for ph, lift, pan in r.steps if ph == "SCAN"]
    lifts = [lift for lift, _ in scan]
    assert min(lifts) < 0.3 and max(lifts) > 0.7               # the lift went up during the scan...
    assert len({round(pan, 2) for lift, pan in scan if lift < 0.3}) > 1   # ...while the head was already panning


class GripperEyes(FakeRobot):
    """The head never sees the bottle (the stowed gripper in its way, as on robot 3061); the
    gripper camera does whenever the wrist is straight and the bottle is within 1 m of the
    gripper, inside its +-35 deg view out to the arm's side, even with the arm in."""

    def _update_seen(self):
        self.head_blind = True
        super()._update_seen()
        if not self.visible or self.j["wrist_yaw"] > 0.3:
            return
        pb = self.to_base(self.bottle_w)
        gp = self.grasp_point_base()
        d = pb[:2] - gp[:2]
        if 0.05 < np.linalg.norm(d) < 1.0 and abs(math.atan2(d[0], -d[1])) < math.radians(35):
            self.seen_t["gripper"] = self.t
            self.gmeas = getattr(self, "gmeas", []) + [(self.t, pb.copy())]


def test_the_gripper_camera_alone_can_find_the_bottle_in_the_scan():
    # bottle 0.9 m out to the arm's side: the head is blind, the stowed gripper camera sees it
    r = GripperEyes((0.0, -1.3, 0.88))
    res = run(r)
    assert res.ok and r.holding, res.log
    assert [n for n, _ in res.log].count("SCAN") == 1


@pytest.mark.parametrize("age,expect", [(0.1, "sending images"), (float("inf"), "NO images"),
                                        (12.0, "no image for 12 s")])
def test_a_blind_grasp_says_why_the_gripper_camera_didnt_help(age, expect):
    r = OccludedRobot((1.0, -0.9, 0.88))
    r.gripper_cam_off = True
    r.frame_age = {"gripper": age}
    res = run(r)
    assert res.ok and r.holding, res.log
    blind = [s for n, s in res.log if n == "FINAL_BLIND"]
    assert blind and expect in blind[0], blind


def test_it_waits_longer_for_a_gripper_camera_that_is_sending_images():
    def final_time(age):
        r = OccludedRobot((1.0, -0.9, 0.88))
        r.gripper_cam_off = True
        r.frame_age = {"gripper": age}
        res = Result()
        t_final = None
        for _ in pickup(r, PickupConfig(bottle_height=0.27), res):
            r._step()
            if res.phase == "FINAL" and t_final is None:
                t_final = r.t
            if res.phase == "GRASP":
                return r.t - t_final
    live, dead = final_time(0.1), final_time(float("inf"))
    assert live > dead + 1.5, (live, dead)


def test_a_short_reach_still_gives_the_gripper_camera_a_look():
    r = FakeRobot((1.0, -0.9, 0.88))
    res = run(r)
    assert res.ok
    assert any(n == "GRIPPER_LOOK" for n, _ in res.log), res.log
