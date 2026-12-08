"""
What the pickup task (pickup_task.py) needs from a robot. The MuJoCo sim
(sim/mujoco_robot.py) and the ROS robot (pickup_ros.py) both provide it, so the
same task logic runs on both.

It extends the handoff's RobotInterface (handoff_controller.py) with the head,
straight base moves, the base pose, and the FUSED bottle estimate. Every call
returns at once; motions finish in the wait_* generators (one `yield` = one
control tick), which is how the task stays a plain generator that the sim steps
and the ROS loop ticks.

Frames: "base" = base_link (x forward, y left, z up). "odom" = a fixed frame the
base moves in (world in the sim).
"""
from dataclasses import dataclass

import numpy as np

from water_bottle_robot.manipulation.handoff_controller import RobotInterface


@dataclass
class BottleView:
    """The fused bottle estimate, in the CURRENT base frame."""
    position: np.ndarray       # (3,) m
    cov: np.ndarray            # 3x3
    age: float                 # s since the last accepted camera measurement
    sources: dict              # camera name -> s since it last saw the bottle
    n: int = 0
    generation: int = 0        # changes when the tracker re-locks on a bottle that moved

    @property
    def sigma(self):
        return np.sqrt(np.diag(self.cov))

    def seen_by(self, camera, within=0.6):
        return self.sources.get(camera, 1e9) <= within

    def ok(self, max_sigma=0.03, max_age=1.0):
        """Fresh and precise enough (horizontal) to act on."""
        return self.age <= max_age and float(np.max(self.sigma[:2])) <= max_sigma


class PickupRobot(RobotInterface):
    """RobotInterface (move / set_gripper / joint / arm_effort / gripper_holding / waits)
    plus the pieces below. `move` also takes "head_pan" and "head_tilt"."""

    def send(self):
        """Send queued moves NOW, without waiting for them (for motions watched while they run,
        like the head sweep). Robots that send each move immediately need nothing here."""
        return None

    def base_pose(self):
        """(x, y, yaw) of the base in odom."""
        raise NotImplementedError

    def translate_base(self, dx, speed):
        """Drive straight dx m (+ forward)."""
        raise NotImplementedError

    def turn_base(self, angle, speed):
        """Rotate in place by angle rad (+ = counter-clockwise)."""
        raise NotImplementedError

    drives_velocity = False   # has drive_velocity / stop_base (smooth base paths, base_path.py)

    def drive_velocity(self, v, w):
        """Optional: drive the base at v m/s (+ forward) and w rad/s (+ counter-clockwise) until
        the next call. Call it every control tick (robots stop the base if the calls stop)."""
        raise NotImplementedError

    def stop_base(self):
        """Stop a velocity drive (zero velocity) and go back to position moves. Safe to call
        any time, more than once."""
        return None

    def look_at(self, point_base, speed=1.0):
        """Point the head camera at a point in the base frame."""
        raise NotImplementedError

    def bottle(self):
        """BottleView or None (never seen / lost)."""
        raise NotImplementedError

    def forget_bottle(self):
        """Drop the current estimate (e.g. after a failed grasp it may have moved)."""
        raise NotImplementedError

    def obstacle_map(self):
        """Optional: a perception.occupancy.LocalMap of what's around (in odom), or None. With
        one, the base is placed on a clear route (e.g. around a table to its far side)."""
        return None

    def clear_obstacle_map(self):
        """Optional: start the obstacle map over (before surveying around the bottle)."""
        return None

    def marker_cameras(self):
        """Optional: the camera streams that detect the bottle by its ArUco markers ('gripper',
        'head_markers', ...): their sightings are certain to be the bottle. () if none/unknown."""
        return ()

    def camera_frame_age(self, camera):
        """Optional: seconds since the camera's last image (inf: none at all), or None if the
        robot can't tell. Tells a stalled camera from one that just doesn't see the bottle."""
        return None

    def gripper_empty(self, empty):
        """Optional: tell the head's detector the gripper is empty (True) or about to hold the bottle
        (False). While it's empty a detection at the gripper itself is never the bottle."""

    def scan_points(self):
        """Optional: the latest base lidar scan as odom (x, y) points (N x 2), or None if there's
        no fresh one. Parking checks its way is clear on it."""
        return None

    def lift_effort(self):
        """Lift motor effort (for feeling contact when placing). Units are the robot's own."""
        return 0.0

    def now(self):
        """The robot's clock (s): the same clock as camera_points' times."""
        raise NotImplementedError

    def camera_points(self, camera, since):
        """This camera's OWN bottle measurements (not fused with the others) taken after time
        `since` (now()), as base-frame positions. [] if the robot can't tell."""
        return []

    def gripper_effort(self):
        """Gripper motor effort (the robot's own units), or None if unknown. Only compared with
        the same robot's empty-close effort, measured in the same run."""
        return None

    senses_holding = True   # gripper_holding() is meaningful (False on our real robot: bendy fingers)

    def stream_visible(self):
        """For filling (manipulation/fill_task.py): True/False if the gripper camera can tell whether
        a water stream is flowing from the spout, None if it can't tell. None is fine -- the fill
        then relies on the weight (lift_effort) alone. Flow != filling: see docs/bottle_filling.md."""
        return None
