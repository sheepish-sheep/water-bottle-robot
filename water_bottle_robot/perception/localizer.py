"""
Fuse bottle measurements from several cameras into one estimate, in a fixed frame
(odom on the robot: the estimate stays put while the base turns and drives).

A Kalman filter on the bottle's 3D position with a "random walk" motion model:
  - predict: the bottle may drift (a person holding it: q ~ 5 cm/sqrt(s); on a table: tiny)
  - update:  each camera measurement, weighted by its own uncertainty (measure.py),
             rotated into the fixed frame. The gripper camera's ~1 cm beats the head
             camera's ~3-5 cm, so it takes over as the arm closes in.
  - gate:    a measurement far outside the current uncertainty (a second bottle, a bad
             box) is rejected; if it keeps happening, the bottle really moved: restart there.

Pure numpy, no ROS: the ROS node (bottle_localizer.py) and the MuJoCo sim both use it.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class TrackerConfig:
    q: float = 0.05            # m/sqrt(s): how fast the bottle may wander (person-held)
    gate: float = 16.0         # chi-square, 3 dof (~99.9%): reject measurements farther than this
    reacquire_after: int = 8   # consecutive rejected-but-consistent measurements -> restart there
                               # (high: a marker read through a clear bottle can give a few in a row)
    init_sigma: float = 0.5    # m, before the first measurement
    max_age: float = 3.0       # s without a measurement -> estimate is "lost"
    # Errors that DON'T average out (a slightly wrong diameter, a camera calibration offset): the
    # filter treats measurements as independent, so without a floor it gets overconfident.
    min_sigma: float = 0.006


@dataclass
class Estimate:
    position: np.ndarray       # fixed frame (m)
    cov: np.ndarray            # 3x3
    age: float                 # s since the last accepted measurement
    sources: dict              # camera -> s since its last accepted measurement
    n: int                     # accepted measurements since (re)start
    generation: int = 0        # +1 every time the tracker restarts on a moved bottle

    @property
    def sigma(self):
        return np.sqrt(np.diag(self.cov))

    def ok(self, max_sigma=0.03, max_age=1.0):
        """Good enough to act on."""
        return self.age <= max_age and float(np.max(self.sigma[:2])) <= max_sigma


class BottleTracker:
    def __init__(self, cfg: TrackerConfig = TrackerConfig()):
        self.cfg = cfg
        self.x = None
        self.P = None
        self.t = None
        self.last_accept = None
        self.last_by_source = {}
        self.n = 0
        self.generation = 0
        self._rejects = []         # recent rejected measurements (for re-acquiring)

    def reset(self):
        g = self.generation
        self.__init__(self.cfg)
        self.generation = g + 1

    def _predict(self, t):
        if self.t is not None and t > self.t:
            self.P = self.P + np.eye(3) * (self.cfg.q ** 2) * (t - self.t)
        self.t = t if self.t is None else max(self.t, t)

    def _start(self, z, R, t, source):
        if self.x is not None:
            self.generation += 1
        self.x, self.P, self.t = np.array(z, float), np.array(R, float), t
        self.last_accept, self.n = t, 1
        self.last_by_source = {source: t}
        self._rejects = []

    def update(self, z, R, t, source="?"):
        """z: measured position (fixed frame), R: its 3x3 covariance, t: time (s).
        Returns True if accepted."""
        z, R = np.asarray(z, float), np.asarray(R, float)
        if self.x is None or (self.last_accept is not None and t - self.last_accept > self.cfg.max_age * 3):
            self._start(z, R, t, source)
            return True
        self._predict(t)
        S = self.P + R
        y = z - self.x
        d2 = float(y @ np.linalg.solve(S, y))
        if d2 > self.cfg.gate:
            self._rejects.append((z, R, t, source))
            self._rejects = self._rejects[-self.cfg.reacquire_after:]
            if len(self._rejects) >= self.cfg.reacquire_after:
                zs = np.array([r[0] for r in self._rejects])
                if np.max(np.linalg.norm(zs - zs.mean(0), axis=1)) < 0.05:   # they agree with each other
                    last = self._rejects[-1]
                    self._start(zs.mean(0), last[1], last[2], last[3])
                    return True
            return False
        K = self.P @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(3) - K) @ self.P
        self.last_accept, self.n = t, self.n + 1
        self.last_by_source[source] = t
        self._rejects = []
        return True

    def estimate(self, t):
        if self.x is None:
            return None
        P = self.P + np.eye(3) * (self.cfg.q ** 2) * max(0.0, t - self.t)
        P = P + np.eye(3) * self.cfg.min_sigma ** 2
        age = t - self.last_accept
        if age > self.cfg.max_age:
            return None
        return Estimate(self.x.copy(), P, age, {k: t - v for k, v in self.last_by_source.items()}, self.n,
                        self.generation)


def camera_to_fixed(point_cam, sigma_cam, R_fixed_cam, t_fixed_cam):
    """A camera measurement in the fixed frame: point and 3x3 covariance."""
    R = np.asarray(R_fixed_cam, float)
    p = R @ np.asarray(point_cam, float) + np.asarray(t_fixed_cam, float)
    C = R @ np.diag(np.asarray(sigma_cam, float) ** 2) @ R.T
    return p, C
