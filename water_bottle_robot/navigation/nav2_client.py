"""
A small Nav2 NavigateToPose client with a timeout and cancel, for a node that is already being
spun (HelloNode spins itself in a background thread; anything else: spin it in one too).

    nav = Nav2Client(node, "/local_nav/navigate_to_pose", frame="odom")
    nav.wait_ready(5.0)
    nav.start(x, y, yaw)                  # returns at once
    while nav.status() in ("sending", "active"): ...   # poll from your control loop
    nav.cancel()                          # any time: Ctrl-C, an abort, a timeout
    ok, why = nav.go(x, y, yaw, timeout=90.0)          # or blocking, cancels on timeout / Ctrl-C

Statuses: idle, sending, rejected, active, succeeded, aborted, canceled, failed (no server /
no answer). launch/local_nav.launch.py runs the server under the local_nav namespace, so it
can run next to a map-based Nav2 (parcs_stretch_nav2, /navigate_to_pose) without clashing.
"""
import math
import threading
import time

DONE = ("succeeded", "aborted", "canceled", "rejected", "failed")


def pose_stamped(x, y, yaw, frame, stamp=None):
    from geometry_msgs.msg import PoseStamped
    p = PoseStamped()
    p.header.frame_id = frame
    if stamp is not None:
        p.header.stamp = stamp
    p.pose.position.x, p.pose.position.y = float(x), float(y)
    p.pose.orientation.z, p.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    return p


class Nav2Client:
    def __init__(self, node, action="/local_nav/navigate_to_pose", frame="odom"):
        from nav2_msgs.action import NavigateToPose
        from rclpy.action import ActionClient
        self.node, self.frame, self.action = node, frame, action
        self.client = ActionClient(node, NavigateToPose, action)
        self._lock = threading.Lock()
        self._state, self._why = "idle", ""
        self._handle = None
        self._goal_id = 0          # callbacks of an older goal are ignored
        self.feedback = None       # last NavigateToPose.Feedback (distance_remaining, recoveries, ...)

    def wait_ready(self, timeout=5.0):
        return self.client.wait_for_server(timeout_sec=timeout)

    def status(self):
        with self._lock:
            return self._state

    def reason(self):
        with self._lock:
            return self._why

    def _set(self, gid, state, why=""):
        with self._lock:
            if gid == self._goal_id:
                self._state, self._why = state, why

    def start(self, x, y, yaw):
        """Send a goal (cancelling any previous one). Returns at once; poll status()."""
        from nav2_msgs.action import NavigateToPose
        self.cancel()
        if not self.client.server_is_ready():
            with self._lock:
                self._goal_id += 1
                self._state, self._why = "failed", f"no Nav2 action server at {self.action} (start local_nav.launch.py)"
            return
        goal = NavigateToPose.Goal()
        goal.pose = pose_stamped(x, y, yaw, self.frame, self.node.get_clock().now().to_msg())
        with self._lock:
            self._goal_id += 1
            gid = self._goal_id
            self._state, self._why, self._handle, self.feedback = "sending", "", None, None
        fut = self.client.send_goal_async(goal, feedback_callback=lambda m: setattr(self, "feedback", m.feedback))
        fut.add_done_callback(lambda f: self._on_accept(gid, f))

    def _on_accept(self, gid, fut):
        h = fut.result()
        if h is None or not h.accepted:
            self._set(gid, "rejected", "Nav2 rejected the goal")
            return
        with self._lock:
            if gid != self._goal_id:          # cancelled (or replaced) while it was being sent
                h.cancel_goal_async()
                return
            self._handle, self._state = h, "active"
        h.get_result_async().add_done_callback(lambda f: self._on_result(gid, f))

    def _on_result(self, gid, fut):
        from action_msgs.msg import GoalStatus
        r = fut.result()
        st = getattr(r, "status", None)
        name = {GoalStatus.STATUS_SUCCEEDED: "succeeded", GoalStatus.STATUS_ABORTED: "aborted",
                GoalStatus.STATUS_CANCELED: "canceled"}.get(st, "failed")
        self._set(gid, name, "" if name == "succeeded" else f"Nav2 {name} the goal")

    def cancel(self):
        """Cancel the current goal (if any). Safe to call any time, more than once."""
        with self._lock:
            h, active = self._handle, self._state in ("sending", "active")
            if active:
                self._goal_id += 1               # a goal still being sent gets cancelled on acceptance
                self._state, self._why = "canceled", "cancelled by us"
            self._handle = None
        if h is not None and active:
            try:
                h.cancel_goal_async()
            except Exception as e:                # shutting down
                print("nav2 cancel:", e)

    def go(self, x, y, yaw, timeout=90.0, poll=0.05):
        """Blocking: (ok, reason). Cancels the goal on timeout or Ctrl-C (and re-raises it)."""
        self.start(x, y, yaw)
        t0 = time.time()
        try:
            while self.status() not in DONE:
                if time.time() - t0 > timeout:
                    self.cancel()
                    return False, f"Nav2 didn't arrive in {timeout:.0f} s"
                time.sleep(poll)
        except BaseException:
            self.cancel()
            raise
        return self.status() == "succeeded", self.reason()
