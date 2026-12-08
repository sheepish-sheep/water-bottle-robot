#!/usr/bin/env python3
"""
Drive Stretch to the NEAREST water fountain from wherever it starts.

Nav2 plans the route on the map; by default our own reactive obstacle
avoidance (water_bottle_robot/reactive/obstacle_avoidance.py's decide()) does the driving.

Needs Nav2 running first (on the robot: the class repo's
`ros2 launch parcs_stretch_nav2 navigation.launch.py teleop_type:=keyboard`).

1) Record fountains once. Saved to ~/.ros/water_bottle_robot/fountains.yaml
   (or $WBR_FOUNTAINS_FILE). Either:
   a) On the robot (most accurate): localize, drive it with teleop to where it
      should stop, FACING the fountain, then
          ros2 run water_bottle_robot go_to_fountain --add-here east_hall
      This saves the robot's current pose from AMCL/tf.
   b) From the map only (RViz "Publish Point" tool, two clicks):
          ros2 run water_bottle_robot go_to_fountain --add east_hall
      click 1 = floor spot where the robot should STOP (~0.6 m out from the fountain)
      click 2 = the fountain itself (sets which way the robot faces at the end)
   Repeat for each fountain. Re-using a name overwrites that fountain.
   Before saving, both check Nav2's global costmap: a spot inside a keep-out zone, a wall or too
   close to one can never be planned to, so it offers the nearest spot that can (reached without
   crossing a wall) instead. Step by step for the real robot: docs/fountain_real_robot.md.

2) Go:
       ros2 run water_bottle_robot go_to_fountain                       # global localization + reactive driving
       ros2 run water_bottle_robot go_to_fountain --localize manual     # you set "2D Pose Estimate" in RViz first;
                                                                        # it shows AMCL's pose and asks before driving
       ros2 run water_bottle_robot go_to_fountain --controller nav2     # let Nav2's own controller drive instead

How it works:
  * Localize: --localize global calls AMCL's /reinitialize_global_localization
    (guesses spread over the whole map) and spins slowly in place until the
    pose uncertainty is small. Long similar hallways can fool it; if so, set
    the pose by hand in RViz and use --localize manual.
  * Nearest fountain = shortest PLANNED path (Nav2 planner), not straight-line
    distance, so walls are accounted for.
  * --controller reactive: every lidar scan, take a point on the path
    --lookahead m ahead of the robot, turn it into a heading relative to the
    robot's front, and hand that to decide() as goal_heading. decide() does the
    obstacle avoidance. Replans if the robot ends up --replan-dist m off the path.
    Stuck = hasn't moved or turned for 4 s, or hasn't got closer along the path for
    30 s: it backs up and replans; after --handover-after times, Nav2's controller
    drives the rest. Until then Nav2's controller is never sent a goal, so the two
    don't fight over cmd_vel.
  * --controller nav2: sends the fountain to Nav2 (goToPose); Nav2 avoids obstacles.
    Nav2's /cmd_vel is forwarded to --cmd-topic (the class launch doesn't).
  * At the end, turns in place to face the fountain.

3) Fountains Nav2 can't reach (the WVH one is in a nook behind a keep-out strip): the entry's
   x, y, yaw is a STAGING spot Nav2 can reach (the nook's mouth) and its `final` is where the robot
   was parked by hand. After reaching the staging spot, a FINISH step (navigation/fountain_finish.py)
   drives the last bit without Nav2: turn toward the final spot, drive straight to it slowly, turn to
   its heading. It never swerves: if the lidar sees anything in the way it stops and gives up.
     * Recording: when --add/--add-here offers a reachable spot and you take it, the spot you were
       at is kept as `final` automatically. Or, parked at the fountain:
           ros2 run water_bottle_robot go_to_fountain --add-final fountain
     * --finish map (default): the final spot straight from the saved map coordinates.
     * --finish camera: first the head camera finds an ArUco marker (DICT_6X6_250) taped beside the
       fountain and corrects the final spot by how far the marker seems to have moved since it was
       recorded (cancels AMCL's error). Record the marker once, parked at the fountain, with the
       head camera running:  --add-final fountain --marker-id 23 --marker-size 0.14
     * --finish none: stop at the staging spot.

Ctrl+C stops the robot.
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import yaml

from water_bottle_robot.navigation import fountain_finish as ff
from water_bottle_robot.reactive.obstacle_avoidance import DEFAULTS, clean_scan, decide, rear_min, wrap

# Outside the package: an installed package's own folder gets overwritten on every rebuild.
# AMCL's initial_pose in the class params (parcs_stretch_nav2 config/nav2_voxel_params.yaml).
# If AMCL still reports this, nobody set '2D Pose Estimate'.
AMCL_DEFAULT_START = (19.0, 19.0)

FOUNTAINS_FILE = os.environ.get("WBR_FOUNTAINS_FILE",
                                os.path.expanduser("~/.ros/water_bottle_robot/fountains.yaml"))


# ---------- pure geometry (no ROS, testable anywhere) ----------

def path_length(pts):
    """pts: Nx2 array. Total length in m."""
    if len(pts) < 2:
        return 0.0
    return float(np.sum(np.hypot(*np.diff(pts, axis=0).T)))


def closest_index(pts, x, y, start=0):
    """Index of the path point closest to (x, y), searching from `start` on
    (so the robot never jumps back to an earlier part of the path)."""
    d = np.hypot(pts[start:, 0] - x, pts[start:, 1] - y)
    i = int(np.argmin(d))
    return start + i, float(d[i])


def lookahead_point(pts, i0, x, y, dist):
    """First path point at/after index i0 that is at least `dist` from the
    robot; the path's last point if none is that far."""
    d = np.hypot(pts[i0:, 0] - x, pts[i0:, 1] - y)
    far = np.nonzero(d >= dist)[0]
    j = i0 + int(far[0]) if far.size else len(pts) - 1
    return pts[j]


def heading_to(px, py, x, y, yaw):
    """Direction of (px, py) relative to the robot's front, radians (+ = left)."""
    return wrap(math.atan2(py - y, px - x) - yaw)


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


# A costmap cell (nav_msgs/OccupancyGrid scale) at or above this is a wall, a keep-out zone, or
# so close to one that the robot's body would touch it: Nav2 can't plan to it.
BLOCKED_COST = 99


# A map cell (nav_msgs/OccupancyGrid, 0..100) at or above this is a wall (map_server's occupied_thresh 0.65).
MAP_WALL = 65


def map_on_grid(width, height, res, ox, oy, map_data, map_w, map_h, map_res, map_ox, map_oy):
    """The map's values (-1 unknown/outside, 0..100) at each cell centre of a width x height grid."""
    m = np.asarray(map_data, dtype=np.int16).reshape(map_h, map_w)
    mc = np.floor((ox + (np.arange(width) + 0.5) * res - map_ox) / map_res).astype(int)
    mr = np.floor((oy + (np.arange(height) + 0.5) * res - map_oy) / map_res).astype(int)
    inside = (mr[:, None] >= 0) & (mr[:, None] < map_h) & (mc[None, :] >= 0) & (mc[None, :] < map_w)
    vals = m[np.clip(mr, 0, map_h - 1)[:, None], np.clip(mc, 0, map_w - 1)[None, :]]
    return np.where(inside, vals, -1).astype(np.int16)


def read_pgm(path):
    """A binary (P5) or plain (P2) PGM image as a 2-D array (row 0 = top) and its max value."""
    with open(path, "rb") as f:
        data = f.read()
    toks, i = [], 0
    while len(toks) < 4:                           # magic, width, height, maxval; skip # comments
        while data[i:i + 1].isspace():
            i += 1
        if data[i:i + 1] == b"#":
            i = data.index(b"\n", i)
            continue
        j = i
        while not data[j:j + 1].isspace():
            j += 1
        toks.append(data[i:j].decode())
        i = j
    magic, w, h, maxval = toks[0], int(toks[1]), int(toks[2]), int(toks[3])
    if magic == "P5":
        dt = np.uint8 if maxval < 256 else np.dtype(">u2")
        px = np.frombuffer(data, dtype=dt, count=w * h, offset=i + 1)
    elif magic == "P2":
        px = np.array(data[i:].split()[:w * h], dtype=np.int32)
    else:
        raise ValueError(f"{path} is not a PGM image")
    return px.reshape(h, w).astype(np.int32), maxval


def scanned_floor(yaml_path):
    """The floor the lidar actually saw when the map was made (white in the image), as a flat list
    in OccupancyGrid order (row 0 = bottom) plus (width, height, resolution, origin x, origin y).
    map_server publishes unscanned (grey) floor as free when the yaml's free_thresh is above grey's
    0.2, as on the class WVH map, so /map alone can't tell the two apart."""
    with open(yaml_path) as f:
        info = yaml.safe_load(f)
    img = info["image"] if os.path.isabs(info["image"]) else os.path.join(os.path.dirname(yaml_path), info["image"])
    if img.lower().endswith(".pgm"):
        px, maxval = read_pgm(img)
    else:
        from PIL import Image                      # only for maps saved as png etc.
        px, maxval = np.asarray(Image.open(img).convert("L"), dtype=np.int32), 255
    bright = px / float(maxval)
    occ = bright if info.get("negate", 0) else 1.0 - bright
    white = np.flipud(occ < 0.05)
    h, w = white.shape
    return white.astype(np.int16).ravel().tolist(), (w, h, float(info["resolution"]),
                                                     float(info["origin"][0]), float(info["origin"][1]))


def main_area(g, floor=None):
    """Cells of the 4-connected area Nav2 can plan through (cost 0..98, or unknown, which the
    class planner allows) that holds the most scanned floor (floor: same grid, 1 = scanned), or
    the most cells if floor is None. On WVH that's the hallways. Everything else is cut off from
    them: e.g. the grey, unscanned space around the building, which the map turns into free floor,
    so Nav2 counts it as open, but only a start out there could plan to it."""
    h, w = g.shape
    open_ = (g < BLOCKED_COST).ravel()          # includes -1 (unknown)
    weight = None if floor is None else (np.asarray(floor).ravel() > 0)
    label = np.zeros(h * w, dtype=np.int32)
    best_id, best_n, cur = 0, 0, 0
    for s in np.flatnonzero(open_):
        if label[s]:
            continue
        cur += 1
        label[s] = cur
        stack, n = [int(s)], 0
        while stack:
            i = stack.pop()
            n += 1 if weight is None else int(weight[i])
            r, c = divmod(i, w)
            for j, inside in ((i - w, r > 0), (i + w, r < h - 1), (i - 1, c > 0), (i + 1, c < w - 1)):
                if inside and open_[j] and not label[j]:
                    label[j] = cur
                    stack.append(j)
        if n > best_n:
            best_id, best_n = cur, n
    return (label == best_id).reshape(h, w) if best_n else np.zeros((h, w), dtype=bool)


# Costmap value (OccupancyGrid scale) at about 0.5 m from a wall or keep-out zone with the class
# params (robot_radius 0.27, inflation_radius 0.55, cost_scaling_factor 1.0): 253*exp(-(0.5-0.27)) =
# 201 -> 78 on the 0..100 scale. Spots at or below it leave room to turn in place, also with the
# bottle-holding wrist sticking out; a spot right at the edge of what Nav2 accepts (98) doesn't.
ROOMY_COST = 78


def check_spot(cost, width, height, res, ox, oy, x, y, map_vals=None, floor=None, search_r=3.0, prefer_cost=None):
    """Can Nav2 plan to (x, y) from the rest of the map? cost: flat row-major costmap values (-1
    unknown, 0..100), e.g. the global costmap, which includes walls, keep-out zones and the robot's
    size. map_vals: the map on the same grid (map_on_grid), used to search only through open floor,
    never through walls. floor: scanned floor on the same grid (scanned_floor + map_on_grid), to
    find the hallways (main_area); without it, any open area counts. Returns (cost_here, fine,
    nearest): cost_here is None if (x, y) is off the costmap; fine says whether Nav2 can plan to
    (x, y) from the hallways; if not,
    nearest is the closest such (x, y) within search_r m that the robot could get to from (x, y)
    without crossing a wall (None if none). prefer_cost: if set, nearest is the closest one whose
    cost is at most this (roomier: farther from walls) if there is one within search_r, else the
    closest one at all."""
    g = np.asarray(cost, dtype=np.int16).reshape(height, width)
    mv = None if map_vals is None else np.asarray(map_vals, dtype=np.int16).reshape(height, width)
    c, r = int(math.floor((x - ox) / res)), int(math.floor((y - oy) / res))
    if not (0 <= r < height and 0 <= c < width):
        return None, False, None
    here = int(g[r, c])
    main = np.ones_like(g, dtype=bool) if floor is None else main_area(g, floor)

    def ok(rr, cc):
        return 0 <= g[rr, cc] < BLOCKED_COST and main[rr, cc] and (mv is None or 0 <= mv[rr, cc] < MAP_WALL)

    def passable(rr, cc):   # open floor (a keep-out zone is open floor too, just not a place to stop)
        return (0 <= mv[rr, cc] < MAP_WALL) if mv is not None else g[rr, cc] >= 0

    if ok(r, c):
        return here, True, None
    # Walk outward from the robot through open floor, one cell at a time (breadth-first), and take
    # the first good cells found: the closest by walking, not as the crow flies, so a spot just
    # behind a wall that's only reachable the long way round loses to one on the robot's side.
    n = int(search_r / res)
    seen, frontier, best, roomy = {(r, c)}, [(r, c)], None, None
    while frontier and (roomy is None if prefer_cost is not None else best is None):
        nxt = []
        for rr, cc in frontier:
            # 4-connected on purpose: a sloped wall on the map is a staircase of cells touching only
            # at corners, and diagonal steps would slip through it.
            for a, b in ((rr + 1, cc), (rr - 1, cc), (rr, cc + 1), (rr, cc - 1)):
                if ((a, b) in seen or not (0 <= a < height and 0 <= b < width)
                        or math.hypot(a - r, b - c) > n or not passable(a, b)):
                    continue
                seen.add((a, b))
                nxt.append((a, b))
                if ok(a, b):
                    d = math.hypot(a - r, b - c)   # among equally short walks, the closest
                    if best is None:
                        best = (d, a, b)
                    elif d < best[0] and (prefer_cost is None or roomy is None):
                        best = (d, a, b)
                    if prefer_cost is not None and g[a, b] <= prefer_cost and (roomy is None or d < roomy[0]):
                        roomy = (d, a, b)
        frontier = nxt
    best = roomy or best
    if best is None:
        return here, False, None
    return here, False, (float(ox + (best[2] + 0.5) * res), float(oy + (best[1] + 0.5) * res))


class ProgressWatch:
    """Notices when the robot isn't getting anywhere, whatever it was told to do: it hasn't moved
    `move` m or turned `turn` rad in `still_s` s (e.g. the avoidance's pull toward the goal and push
    away from obstacles cancel out and it sits still), or it hasn't got `gain` m closer to the
    goal in `progress_s` s (e.g. it keeps swinging back and forth in a tight spot)."""

    def __init__(self, still_s=4.0, progress_s=30.0, move=0.05, turn=math.radians(15), gain=0.25):
        self.still_s, self.progress_s, self.move, self.turn, self.gain = still_s, progress_s, move, turn, gain
        self.anchor = self.best = None

    def reset(self, t, x, y, yaw, dist):
        self.anchor = (t, x, y, yaw)
        self.best = (t, dist)

    def update(self, t, x, y, yaw, dist):
        """Returns None, or why the robot is stuck (and starts watching afresh)."""
        if self.anchor is None:
            self.reset(t, x, y, yaw, dist)
            return None
        t0, x0, y0, yaw0 = self.anchor
        if math.hypot(x - x0, y - y0) > self.move or abs(wrap(yaw - yaw0)) > self.turn:
            self.anchor = (t, x, y, yaw)
        if dist < self.best[1] - self.gain:
            self.best = (t, dist)
        why = None
        if t - self.anchor[0] > self.still_s:
            why = f"hasn't moved for {self.still_s:.0f} s"
        elif t - self.best[0] > self.progress_s:
            why = f"hasn't got {self.gain:.2f} m closer to the fountain in {self.progress_s:.0f} s"
        if why:
            self.reset(t, x, y, yaw, dist)
        return why


def load_fountains(path=FOUNTAINS_FILE):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return (yaml.safe_load(f) or {}).get("fountains", []) or []


def save_fountains(fountains, path=FOUNTAINS_FILE):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump({"fountains": fountains}, f, sort_keys=False)


# ---------- ROS ----------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--add", metavar="NAME", help="record a fountain from two RViz Publish Point clicks")
    ap.add_argument("--add-here", metavar="NAME",
                    help="record a fountain at the robot's current pose (park it facing the fountain first)")
    ap.add_argument("--controller", choices=["reactive", "nav2"], default="reactive")
    ap.add_argument("--localize", choices=["global", "manual", "none"], default="global",
                    help="none = pose is already known (e.g. the sim, which has no AMCL)")
    ap.add_argument("--max-v", type=float, default=0.2, help="m/s (reactive mode)")
    ap.add_argument("--min-v", type=float, default=0.05, help="m/s, smallest forward command that moves the robot")
    ap.add_argument("--lookahead", type=float, default=0.8, help="m")
    ap.add_argument("--arrive-tol", type=float, default=0.3, help="m from the stop spot counts as arrived")
    ap.add_argument("--replan-dist", type=float, default=1.0, help="m off the path before replanning")
    ap.add_argument("--timeout", type=float, default=None,
                    help="s for the whole drive (default: 120 s + 3x the planned route at --max-v)")
    ap.add_argument("--scan-topic", default="/scan_filtered")
    ap.add_argument("--cmd-topic", default="/stretch/cmd_vel")
    ap.add_argument("--no-stow", action="store_true")
    ap.add_argument("--handover-after", type=int, default=3,
                    help="reactive mode: after getting stuck this many times, let Nav2's controller finish "
                         "the drive (0 = never)")
    ap.add_argument("--map-yaml", default=None,
                    help="the map's .yaml file, if /map_server can't tell (only used when recording)")
    ap.add_argument("--yes", action="store_true",
                    help="don't ask before driving (--localize manual) or before saving a moved spot (--add/--add-here)")
    ap.add_argument("--force", action="store_true",
                    help="--add/--add-here: save the spot even if Nav2 can't plan to it")
    ap.add_argument("--add-final", metavar="NAME",
                    help="parked at fountain NAME (already recorded): save the robot's pose as its final spot, "
                         "reached after the staging spot without Nav2 (and the marker, with --marker-id)")
    ap.add_argument("--finish", choices=["map", "camera", "none"], default="map",
                    help="how to cover the last bit from the staging spot to a fountain's final spot")
    ap.add_argument("--finish-speed", type=float, default=0.08, help="m/s for the finish step")
    ap.add_argument("--finish-timeout", type=float, default=90.0, help="s for the finish step")
    ap.add_argument("--marker-id", type=int, default=None, help="ArUco id beside the fountain (recording)")
    ap.add_argument("--marker-size", type=float, default=0.14, help="m, the marker's black square")
    ap.add_argument("--marker-dict", default="DICT_6X6_250")
    ap.add_argument("--wait", type=float, default=0.0, help="s to stay at the fountain (e.g. while filling)")
    ap.add_argument("--return-to", metavar="X,Y,YAW|here", default=None,
                    help="after the fountain (and --wait), drive back to this map pose: 'here' = where this run "
                         "started; X,Y,YAW = e.g. where a whole trip started (fountain_trip passes it). Backs out "
                         "of the nook first if the fountain has a final spot")
    ap.add_argument("--camera-topic", default="/camera/color/image_raw")
    ap.add_argument("--camera-info-topic", default="/camera/color/camera_info")
    args = ap.parse_args()

    import rclpy
    from geometry_msgs.msg import PointStamped, PoseStamped, PoseWithCovarianceStamped, Twist
    from lifecycle_msgs.srv import GetState
    from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
    from nav_msgs.msg import OccupancyGrid
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import LaserScan
    from std_srvs.srv import Empty, Trigger
    from tf2_ros import Buffer, TransformListener

    rclpy.init()
    nav = BasicNavigator()
    log = nav.get_logger()
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)

    def ask(question):
        """y/N question on the terminal; --yes answers yes."""
        if args.yes:
            return True
        try:
            return input(question + " [y/N] ").strip().lower() in ("y", "yes")
        except EOFError:
            return False

    def map_yaml_path():
        """The map file map_server loaded (its yaml_filename parameter), or --map-yaml."""
        if args.map_yaml:
            return args.map_yaml
        from rcl_interfaces.srv import GetParameters
        cli = nav.create_client(GetParameters, "/map_server/get_parameters")
        if not cli.wait_for_service(timeout_sec=3.0):
            return None
        fut = cli.call_async(GetParameters.Request(names=["yaml_filename"]))
        rclpy.spin_until_future_complete(nav, fut, timeout_sec=5.0)
        vals = fut.result().values if fut.result() else []
        return vals[0].string_value if vals and vals[0].string_value else None

    def save_checked(name, x, y, yaw, fountain_xy):
        """Save a fountain after checking that Nav2 can plan to the spot. fountain_xy: where the
        fountain itself is (to face it if the spot has to move). Returns False if not saved.
        If the spot is moved to one Nav2 can reach, the original is kept as the entry's `final`
        (the finish step drives there from the moved spot without Nav2)."""
        orig, moved = (x, y, yaw), False
        cm = {}
        nav.create_subscription(OccupancyGrid, "/global_costmap/costmap", lambda m: cm.update(m=m), latched)
        nav.create_subscription(OccupancyGrid, "/map", lambda m: cm.update(map=m), latched)
        end = time.monotonic() + 10.0
        while not ("m" in cm and "map" in cm) and time.monotonic() < end:
            rclpy.spin_once(nav, timeout_sec=0.2)
        if "m" not in cm:
            print("WARNING: no /global_costmap/costmap (is Nav2 running?), so I couldn't check that "
                  "Nav2 can reach this spot. Saving it anyway.")
        else:
            m = cm["m"]
            if m.header.frame_id != "map":
                print(f"WARNING: the global costmap is in '{m.header.frame_id}', expected 'map'.")
            o = m.info.origin.position
            mvals = None
            if "map" in cm:
                mp = cm["map"]
                mvals = map_on_grid(m.info.width, m.info.height, m.info.resolution, o.x, o.y,
                                    mp.data, mp.info.width, mp.info.height, mp.info.resolution,
                                    mp.info.origin.position.x, mp.info.origin.position.y)
            floor = None
            try:
                yaml_path = map_yaml_path()
                if yaml_path:
                    fdata, (fw, fh, fres, fox, foy) = scanned_floor(yaml_path)
                    floor = map_on_grid(m.info.width, m.info.height, m.info.resolution, o.x, o.y,
                                        fdata, fw, fh, fres, fox, foy)
            except Exception as e:      # a missing or odd map file only makes the check less strict
                print(f"(couldn't read the map image: {e})")
            if floor is None:
                print("WARNING: couldn't find the map's image file, so I can't tell scanned floor from grey "
                      "(unscanned) space. Check in RViz that the spot is on white floor, or pass --map-yaml.")
            here, fine, near = check_spot(m.data, m.info.width, m.info.height, m.info.resolution, o.x, o.y, x, y,
                                          map_vals=mvals, floor=floor, prefer_cost=ROOMY_COST)
            if not fine:
                why = ("off the map" if here is None else "in unknown (grey) space" if here < 0 else
                       "inside a keep-out zone, a wall, or too close to one" if here >= BLOCKED_COST else
                       "in a pocket cut off from the hallways (e.g. grey, unmapped floor behind a keep-out zone)")
                print(f"\nPROBLEM: this spot ({x:.2f}, {y:.2f}) is {why}, so Nav2 can't plan a path to it "
                      "and driving there would always fail.")
                if near is None:
                    print("There's no reachable spot within 3 m. Drive the robot out toward the open "
                          "hallway and record again" + ("" if args.force else " (or add --force to save it anyway)."))
                    if not args.force:
                        return False
                else:
                    nx, ny = near
                    nyaw = math.atan2(fountain_xy[1] - ny, fountain_xy[0] - nx)
                    print(f"The nearest spot Nav2 can reach is ({nx:.2f}, {ny:.2f}), "
                          f"{math.hypot(nx - x, ny - y):.2f} m away. Nav2 would take the robot there, then the "
                          "finish step drives the rest of the way, straight to this spot, without Nav2.")
                    if ask("Save that spot instead?"):
                        x, y, yaw, moved = nx, ny, nyaw, True
                    elif not args.force:
                        print("Not saved. Move the robot a bit toward the open hallway and record again.")
                        return False
            else:
                print(f"OK: Nav2 can plan to this spot (costmap value {here} of {BLOCKED_COST - 1}).")
        entry = {"name": name, "x": round(float(x), 3), "y": round(float(y), 3), "yaw": round(float(yaw), 3)}
        if moved:
            entry["final"] = {k: round(float(v), 3) for k, v in zip(("x", "y", "yaw"), orig)}
            print(f"The spot you were at is kept as the final spot: ({orig[0]:.2f}, {orig[1]:.2f}).")
        fountains = [e for e in load_fountains() if e["name"] != name] + [entry]
        save_fountains(fountains)
        print(f"saved {entry} to {FOUNTAINS_FILE} ({len(fountains)} fountain(s) total)")
        return True

    # ----- head camera + ArUco marker (the camera version of the finish step) -----
    shared = {}

    def get_tf():
        if "tf" not in shared:
            shared["tf"] = Buffer()
            shared["tfl"] = TransformListener(shared["tf"], nav)
        return shared["tf"]

    def tf_matrix(target, source):
        """4x4 transform target <- source from TF (latest), or None."""
        try:
            t = get_tf().lookup_transform(target, source, Time())
        except Exception:
            return None
        q, p = t.transform.rotation, t.transform.translation
        x, y, z, w = q.x, q.y, q.z, q.w
        T = np.eye(4)
        T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
        T[:3, 3] = [p.x, p.y, p.z]
        return T

    def switch_mode(mode):
        cli = nav.create_client(Trigger, f"/switch_to_{mode}_mode")
        if cli.wait_for_service(timeout_sec=2.0):
            fut = cli.call_async(Trigger.Request())
            rclpy.spin_until_future_complete(nav, fut, timeout_sec=5.0)

    def move_head(pan, tilt, secs=1.5):
        """Pan/tilt the head with the driver's FollowJointTrajectory. If the driver refuses it in
        navigation mode, switch to position mode for the move and back. Returns True if it moved."""
        from builtin_interfaces.msg import Duration
        from control_msgs.action import FollowJointTrajectory
        from rclpy.action import ActionClient
        from trajectory_msgs.msg import JointTrajectoryPoint
        if "head" not in shared:
            shared["head"] = ActionClient(nav, FollowJointTrajectory, "/stretch_controller/follow_joint_trajectory")
        cli = shared["head"]
        if not cli.wait_for_server(timeout_sec=3.0):
            log.warn("no /stretch_controller/follow_joint_trajectory: can't move the head")
            return False
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = ["joint_head_pan", "joint_head_tilt"]
        pt = JointTrajectoryPoint()
        pt.positions = [float(pan), float(max(-1.5, min(0.7, tilt)))]
        pt.time_from_start = Duration(sec=int(secs), nanosec=int((secs % 1) * 1e9))
        goal.trajectory.points = [pt]

        def send():
            fut = cli.send_goal_async(goal)
            rclpy.spin_until_future_complete(nav, fut, timeout_sec=5.0)
            h = fut.result()
            if h is None or not h.accepted:
                return False
            res = h.get_result_async()
            rclpy.spin_until_future_complete(nav, res, timeout_sec=secs + 5.0)
            return res.result() is not None and res.result().result.error_code == 0
        if send():
            return True
        switch_mode("position")
        ok = send()
        switch_mode("navigation")
        return ok

    def look_at(px, py, pz):
        """Point the head camera at map point (px, py, pz), using the head's own TF frames."""
        Tb = tf_matrix("base_link", "map")
        Tpan, Ttilt = tf_matrix("base_link", "link_head_pan"), tf_matrix("base_link", "link_head_tilt")
        if Tb is None or Tpan is None or Ttilt is None:
            log.warn("no TF for the head (base_link -> link_head_pan / link_head_tilt): can't aim it")
            return False
        p = Tb @ [px, py, pz, 1.0]
        a, b = Tpan[:3, 3], Ttilt[:3, 3]
        pan = math.atan2(p[1] - a[1], p[0] - a[0])
        for cand in (pan, pan - 2 * math.pi, pan + 2 * math.pi):      # the head pans -4.04 .. 1.73 rad
            if -4.04 <= cand <= 1.73:
                pan = cand
                break
        tilt = math.atan2(p[2] - b[2], math.hypot(p[0] - b[0], p[1] - b[1]))
        return move_head(pan, tilt)

    def sight_marker(marker_id, size, dictionary, aim, secs=3.0):
        """Look for the ArUco marker around map point `aim` (x, y, z) with the head camera.
        Returns ((x, y, yaw) of the marker on the map, its height z, sightings, spread m) or None."""
        from sensor_msgs.msg import CameraInfo, Image
        from water_bottle_robot.perception.ros_image import imgmsg_to_bgr
        cam = shared.setdefault("cam", {})
        if "subs" not in cam:
            cam["subs"] = (nav.create_subscription(Image, args.camera_topic, lambda m: cam.update(img=m),
                                                   qos_profile_sensor_data),
                           nav.create_subscription(CameraInfo, args.camera_info_topic,
                                                   lambda m: cam.update(info=m), qos_profile_sensor_data))
        end = time.monotonic() + 5.0
        while "info" not in cam and time.monotonic() < end:
            rclpy.spin_once(nav, timeout_sec=0.1)
        if "info" not in cam:
            print(f"No camera info on {args.camera_info_topic}: is the head camera running? (in another terminal: "
                  "ros2 launch stretch_core d435i_high_resolution.launch.py)")
            return None
        K = np.array(cam["info"].k, float).reshape(3, 3)
        D = np.array(cam["info"].d, float) if len(cam["info"].d) else np.zeros(5)
        ax, ay, az = aim
        for dx in (0.0, 0.35, -0.35, 0.7, -0.7):      # look at the aim point, then a bit to each side
            r = tf_matrix("map", "base_link")
            if r is None:
                return None
            side = np.array([-(ay - r[1, 3]), ax - r[0, 3]])
            side = side / max(np.linalg.norm(side), 1e-6)
            look_at(ax + dx * side[0], ay + dx * side[1], az)
            spin_end = time.monotonic() + 0.8           # let the head settle (blurry frames while it moves)
            while time.monotonic() < spin_end:
                rclpy.spin_once(nav, timeout_sec=0.05)
            seen, last, end = [], None, time.monotonic() + secs
            while time.monotonic() < end:
                rclpy.spin_once(nav, timeout_sec=0.05)
                m = cam.get("img")
                if m is None or m is last:
                    continue
                last = m
                T_cm = ff.detect_marker(imgmsg_to_bgr(m), K, D, marker_id, size, dictionary)
                T_mc = tf_matrix("map", m.header.frame_id)
                if T_cm is not None and T_mc is not None:
                    seen.append(ff.marker_pose_2d(T_mc @ T_cm))
            if len(seen) >= 5:
                pose, spread = ff.average_poses([s[0] for s in seen])
                return pose, float(np.mean([s[1] for s in seen])), len(seen), spread
        return None

    def record_marker(entry):
        """Find the marker near the fountain (0.6 m ahead of the robot, at fountain height) and keep
        where it is in the entry. The robot must be parked at the fountain, at its final spot."""
        r, end = None, time.monotonic() + 10.0
        while r is None and time.monotonic() < end:
            rclpy.spin_once(nav, timeout_sec=0.1)
            r = tf_matrix("map", "base_link")
        if r is None:
            print("No map -> base_link transform: can't look for the marker.")
            return
        x, y, yaw = r[0, 3], r[1, 3], math.atan2(r[1, 0], r[0, 0])
        print(f"looking for ArUco {args.marker_id} ({args.marker_dict}, {args.marker_size * 100:.0f} cm) "
              "with the head camera (the head moves)...")
        got = sight_marker(args.marker_id, args.marker_size, args.marker_dict,
                           (x + 0.6 * math.cos(yaw), y + 0.6 * math.sin(yaw), 0.9))
        if got is None:
            print("Marker NOT found. The fountain is saved without it (--finish map still works). Check the "
                  "marker's id/size and that the head camera sees it, then run --add-final again.")
            return
        (mx, my, myaw), mz, n, spread = got
        entry["marker"] = {"id": int(args.marker_id), "size": float(args.marker_size), "dict": args.marker_dict,
                           "x": round(mx, 3), "y": round(my, 3), "z": round(mz, 3), "yaw": round(myaw, 3)}
        print(f"marker {args.marker_id} at ({mx:.2f}, {my:.2f}), {mz:.2f} m up, from {n} sightings "
              f"(spread {spread * 100:.1f} cm)" + ("  <- large: hold still / better light?" if spread > 0.03 else ""))

    # ----- record the final spot (and the marker) at a fountain already recorded -----
    if args.add_final:
        fountains = load_fountains()
        entry = next((e for e in fountains if e["name"] == args.add_final), None)
        if entry is None:
            rclpy.shutdown()
            sys.exit(f"No fountain '{args.add_final}' in {FOUNTAINS_FILE}. Record it first (--add-here / --add).")
        amcl_rec = {}
        nav.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", lambda m: amcl_rec.update(m=m), latched)
        r, end = None, time.monotonic() + 15.0
        while r is None and time.monotonic() < end:
            rclpy.spin_once(nav, timeout_sec=0.2)
            r = tf_matrix("map", "base_link")
        if r is None:
            rclpy.shutdown()
            sys.exit("No map -> base_link transform. Is Nav2/AMCL running and the robot localized?")
        if "m" in amcl_rec:
            c = amcl_rec["m"].pose.covariance
            sxy = math.sqrt(max(c[0], 0) + max(c[7], 0))
            if sxy > 0.3 and not ask(f"WARNING: AMCL isn't sure where the robot is (about +-{sxy:.1f} m). Save anyway?"):
                rclpy.shutdown()
                sys.exit(1)
        x, y, yaw = r[0, 3], r[1, 3], math.atan2(r[1, 0], r[0, 0])
        entry["final"] = {"x": round(float(x), 3), "y": round(float(y), 3), "yaw": round(float(yaw), 3)}
        print(f"final spot for '{args.add_final}': ({x:.2f}, {y:.2f}) facing {math.degrees(yaw):.0f} deg "
              f"({math.hypot(x - entry['x'], y - entry['y']):.2f} m from its staging spot "
              f"({entry['x']:.2f}, {entry['y']:.2f}))")
        if args.marker_id is not None:
            record_marker(entry)
        save_fountains(fountains)
        print(f"saved {entry} to {FOUNTAINS_FILE}")
        rclpy.shutdown()
        return

    # ----- record mode -----
    if args.add:
        clicks = []
        nav.create_subscription(PointStamped, "/clicked_point", lambda m: clicks.append(m), 10)
        print(f"In RViz, pick 'Publish Point' and click where the robot should STOP for '{args.add}' "
              "(about 0.6 m out from the fountain)...")
        while len(clicks) < 1:
            rclpy.spin_once(nav, timeout_sec=0.2)
        print(f"  stop spot: ({clicks[0].point.x:.2f}, {clicks[0].point.y:.2f}). "
              "Now 'Publish Point' again and click the fountain itself...")
        while len(clicks) < 2:
            rclpy.spin_once(nav, timeout_sec=0.2)
        s, f = clicks[0].point, clicks[1].point
        if clicks[0].header.frame_id != "map":
            print(f"WARNING: clicks were in frame '{clicks[0].header.frame_id}', expected 'map'. "
                  "Set RViz's Fixed Frame to map.")
        ok = save_checked(args.add, s.x, s.y, math.atan2(f.y - s.y, f.x - s.x), (f.x, f.y))
        rclpy.shutdown()
        if not ok:
            sys.exit(1)
        return

    # ----- record at the robot's current pose -----
    if args.add_here:
        buf = Buffer()
        TransformListener(buf, nav)
        amcl_rec = {}
        nav.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", lambda m: amcl_rec.update(m=m), latched)
        print("reading the robot's pose (map -> base_link)...")
        pose, end = None, time.monotonic() + 15.0
        while pose is None and time.monotonic() < end:
            rclpy.spin_once(nav, timeout_sec=0.2)
            try:
                t = buf.lookup_transform("map", "base_link", Time())
                pose = (t.transform.translation.x, t.transform.translation.y, yaw_of(t.transform.rotation))
            except Exception:
                pass
        if pose is None:
            rclpy.shutdown()
            sys.exit("No map -> base_link transform. Is Nav2/AMCL running and the robot localized?")
        spin_end = time.monotonic() + 1.0
        while time.monotonic() < spin_end:
            rclpy.spin_once(nav, timeout_sec=0.1)
        if "m" in amcl_rec:
            c = amcl_rec["m"].pose.covariance
            sxy = math.sqrt(max(c[0], 0) + max(c[7], 0))
            if sxy > 0.3:
                print(f"WARNING: AMCL isn't sure where the robot is (about +-{sxy:.1f} m). Drive back and forth "
                      "a little until the red laser dots sit on the map walls in RViz, then record again.")
                if not ask("Save anyway?"):
                    rclpy.shutdown()
                    sys.exit(1)
        x, y, yaw = pose
        print(f"robot is at ({x:.2f}, {y:.2f}) facing {math.degrees(yaw):.0f} deg on the map")
        ok = save_checked(args.add_here, x, y, yaw, (x + 0.6 * math.cos(yaw), y + 0.6 * math.sin(yaw)))
        if ok and args.marker_id is not None:
            fountains = load_fountains()
            entry = next(e for e in fountains if e["name"] == args.add_here)
            record_marker(entry)
            save_fountains(fountains)
        print("Check in RViz that the robot model sits where it really is before trusting this.")
        rclpy.shutdown()
        if not ok:
            sys.exit(1)
        return

    fountains = load_fountains()
    if not fountains:
        sys.exit(f"No fountains in {FOUNTAINS_FILE}. Record some first with --add NAME.")

    cmd_pub = nav.create_publisher(Twist, args.cmd_topic, 10)
    tf_buf = get_tf()         # (shared with the head/marker helpers)
    scan = {}       # latest cleaned scan
    lidar = {}      # lidar yaw in base_link (from tf)
    amcl = {}       # latest /amcl_pose

    def on_scan(m):
        if "off" not in lidar:
            try:
                t = tf_buf.lookup_transform("base_link", m.header.frame_id, Time())
                lidar["off"] = yaw_of(t.transform.rotation)
                log.info(f"lidar mounted at {math.degrees(lidar['off']):.0f} deg in base_link")
            except Exception:
                return
        r, a = clean_scan(m.ranges, m.angle_min, m.angle_increment, m.range_min, m.range_max, lidar["off"])
        scan.update(r=r, a=a, t=time.monotonic())

    nav.create_subscription(LaserScan, args.scan_topic, on_scan, qos_profile_sensor_data)
    nav.create_subscription(
        PoseWithCovarianceStamped, "/amcl_pose", lambda m: amcl.update(msg=m, t=time.monotonic()),
        QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE))

    def spin_for(sec):
        end = time.monotonic() + sec
        while time.monotonic() < end:
            rclpy.spin_once(nav, timeout_sec=0.05)

    def stop():
        cmd_pub.publish(Twist())

    def drive(v, w):
        t = Twist()
        t.linear.x, t.angular.z = float(v), float(w)
        cmd_pub.publish(t)

    def robot_pose():
        """(x, y, yaw) of base_link in the map, or None."""
        try:
            t = tf_buf.lookup_transform("map", "base_link", Time())
        except Exception:
            return None
        return t.transform.translation.x, t.transform.translation.y, yaw_of(t.transform.rotation)

    def call_trigger(name, timeout=20.0):
        cli = nav.create_client(Trigger, name)
        if not cli.wait_for_service(timeout_sec=3.0):
            log.warn(f"{name} not available, skipping")
            return
        fut = cli.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(nav, fut, timeout_sec=timeout)
        res = fut.result()
        log.info(f"{name}: {res.message if res else 'timed out'}")

    def wait_active(node, timeout=120.0):
        cli = nav.create_client(GetState, f"/{node}/get_state")
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if cli.wait_for_service(timeout_sec=1.0):
                fut = cli.call_async(GetState.Request())
                rclpy.spin_until_future_complete(nav, fut, timeout_sec=2.0)
                if fut.result() is not None and fut.result().current_state.label == "active":
                    return True
            log.info(f"waiting for {node} to be active (pressed Startup in RViz?)", throttle_duration_sec=5.0)
            spin_for(1.0)
        return False

    def pose_stamped(x, y, yaw):
        p = PoseStamped()
        p.header.frame_id = "map"
        p.header.stamp = nav.get_clock().now().to_msg()
        p.pose.position.x, p.pose.position.y = float(x), float(y)
        p.pose.orientation.z, p.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        return p

    def plan_to(f):
        """Nav2 planner path from the robot's current pose to fountain f, as Nx2 array (or None)."""
        cur = robot_pose()
        if cur is None:
            return None
        path = nav.getPath(pose_stamped(*cur), pose_stamped(f["x"], f["y"], f["yaw"]), use_start=True)
        if path is None or not path.poses:
            return None
        return np.array([[p.pose.position.x, p.pose.position.y] for p in path.poses])

    def clearance():
        return float(scan["r"].min()) if scan.get("r") is not None and scan["r"].size else float("nan")

    relay = []      # set if Nav2's /cmd_vel is being forwarded (Nav2 is driving)

    # ----- 1. setup -----
    try:
        for node in (["planner_server"] + (["amcl"] if args.localize != "none" else [])
                     + (["bt_navigator"] if args.controller == "nav2" else [])):
            if not wait_active(node):
                sys.exit(f"{node} never became active. Is Nav2 running?")
        if not args.no_stow:
            call_trigger("/stow_the_robot")
        call_trigger("/switch_to_navigation_mode")
        spin_for(1.0)
        end = time.monotonic() + 10.0
        while not scan and time.monotonic() < end:
            log.info(f"waiting for the lidar on {args.scan_topic}...", throttle_duration_sec=3.0)
            rclpy.spin_once(nav, timeout_sec=0.2)
        if not scan:
            msg = (f"No lidar scans on {args.scan_topic} (or no tf from the lidar to base_link). Check "
                   f"'ros2 topic hz {args.scan_topic}'; if only /scan exists, rerun with --scan-topic /scan.")
            if args.controller == "reactive" or args.localize == "global":
                sys.exit(msg)
            log.warn(msg)

        # ----- 2. localize -----
        if args.localize == "global":
            cli = nav.create_client(Empty, "/reinitialize_global_localization")
            if not cli.wait_for_service(timeout_sec=5.0):
                sys.exit("/reinitialize_global_localization not available (is AMCL running?)")
            if not scan:
                spin_for(2.0)
            if clearance() < 0.35:
                sys.exit(f"Something is {clearance():.2f} m away. Move the robot into open space "
                         "so it can spin in place, then rerun.")
            rclpy.spin_until_future_complete(nav, cli.call_async(Empty.Request()), timeout_sec=5.0)
            log.info("global localization: spinning in place until AMCL is confident...")
            amcl.clear()
            start, ok = time.monotonic(), False
            while time.monotonic() - start < 60.0:
                drive(0.0, 0.5)
                rclpy.spin_once(nav, timeout_sec=0.1)
                m = amcl.get("msg")
                if m is not None and time.monotonic() - start > 6.0:  # at least ~half a turn of data
                    c = m.pose.covariance
                    sx, sy, syaw = math.sqrt(max(c[0], 0)), math.sqrt(max(c[7], 0)), math.sqrt(max(c[35], 0))
                    log.info(f"  pose std: x={sx:.2f} m y={sy:.2f} m yaw={math.degrees(syaw):.0f} deg",
                             throttle_duration_sec=2.0)
                    if sx < 0.25 and sy < 0.25 and syaw < 0.25:
                        ok = True
                        break
            stop()
            if not ok:
                sys.exit("AMCL didn't converge. Set '2D Pose Estimate' in RViz and rerun with --localize manual.")
            p = amcl["msg"].pose.pose
            log.info(f"localized at ({p.position.x:.2f}, {p.position.y:.2f})")
            # Long, similar hallways can make AMCL confidently pick the wrong one: show it, ask first.
            print(f"\nAMCL found the robot at ({p.position.x:.2f}, {p.position.y:.2f}) facing "
                  f"{math.degrees(yaw_of(p.orientation)):.0f} deg.")
            if not ask("Is that where the robot really is? Drive now?"):
                sys.exit("Not driving. Set the robot's pose (2D Pose Estimate), then rerun with --localize manual.")
        elif args.localize == "manual":
            log.info("waiting for a pose from AMCL (set '2D Pose Estimate' in RViz)...")
            while "msg" not in amcl:
                rclpy.spin_once(nav, timeout_sec=0.2)
            spin_for(0.5)
            p = amcl["msg"].pose.pose
            px, py, pyaw = p.position.x, p.position.y, yaw_of(p.orientation)
            print(f"\nAMCL thinks the robot is at ({px:.2f}, {py:.2f}) facing {math.degrees(pyaw):.0f} deg.")
            if math.hypot(px - AMCL_DEFAULT_START[0], py - AMCL_DEFAULT_START[1]) < 0.2:
                print("WARNING: that's AMCL's built-in starting guess from the class launch, not a pose you "
                      "set. Unless the robot really is there, set '2D Pose Estimate' in RViz first.")
            if not ask("Is the robot model in RViz where the robot really is, with the red laser dots on "
                       "the walls? Drive now?"):
                sys.exit("Not driving. Set '2D Pose Estimate' in RViz, then run this again.")
        while robot_pose() is None:
            log.info("waiting for map -> base_link tf...", throttle_duration_sec=3.0)
            rclpy.spin_once(nav, timeout_sec=0.2)
        if args.return_to == "here":
            args.return_to = robot_pose()
        elif args.return_to is not None:
            try:
                args.return_to = tuple(float(v) for v in args.return_to.split(","))
                assert len(args.return_to) == 3
            except (ValueError, AssertionError):
                sys.exit(f"--return-to needs X,Y,YAW (map, m and rad) or 'here', not {args.return_to!r}")

        # ----- 3. nearest fountain by planned path length -----
        best = None
        for f in fountains:
            pts = plan_to(f)
            if pts is None:
                log.warn(f"  {f['name']}: no path")
                continue
            length = path_length(pts)
            log.info(f"  {f['name']}: {length:.1f} m")
            if best is None or length < best[1]:
                best = (f, length, pts)
        if best is None:
            sys.exit("Nav2 found no path to any fountain from here. Either the robot's pose in RViz is wrong "
                     "(set 2D Pose Estimate again), it's standing in a keep-out zone or right against a wall "
                     "(drive it into the open), or something the lidar sees is blocking the way (a person, "
                     "a cart, a closed door).")
        goal, length, pts = best
        if args.timeout is None:
            args.timeout = 120.0 + 3.0 * length / max(args.max_v, 0.05)
        log.info(f"going to '{goal['name']}' ({length:.1f} m away, giving up after {args.timeout:.0f} s)")

        # ----- 4. drive -----
        def drive_nav2(goal, start, timeout):
            """Let Nav2's own controller drive to `goal` (it avoids obstacles itself)."""
            # The class launch (parcs_stretch_nav2 navigation.launch.py) leaves Nav2's controller on
            # /cmd_vel, but the driver listens on /stretch/cmd_vel: pass the commands on.
            if args.cmd_topic != "/cmd_vel" and not relay:
                relay.append(nav.create_subscription(Twist, "/cmd_vel", cmd_pub.publish, 10))
                log.info(f"forwarding Nav2's /cmd_vel to {args.cmd_topic}")
            if not wait_active("bt_navigator", timeout=10.0):
                sys.exit("bt_navigator isn't active, so Nav2 can't drive. Is Nav2 running?")
            nav.goToPose(pose_stamped(goal["x"], goal["y"], goal["yaw"]))
            while not nav.isTaskComplete():
                fb = nav.getFeedback()
                if fb:
                    log.info(f"Nav2 driving, distance left: {fb.distance_remaining:.2f} m", throttle_duration_sec=2.0)
                if time.monotonic() - start > timeout:
                    nav.cancelTask()
                    sys.exit("timed out")
            if nav.getResult() != TaskResult.SUCCEEDED:
                sys.exit(f"Nav2 didn't reach '{goal['name']}': {nav.getResult()}")

        def finish(goal):
            """Staging spot -> final spot, without Nav2 (fountain_finish.py). Exits if it can't."""
            f = goal["final"]
            target = (f["x"], f["y"], f["yaw"])
            stop()
            if args.finish == "camera":
                mk = goal.get("marker")
                if mk is None:
                    log.warn("--finish camera, but no marker was recorded for this fountain: using the map spot. "
                             "Record one at the fountain with --add-final NAME --marker-id ID")
                else:
                    got = sight_marker(mk["id"], mk["size"], mk.get("dict", "DICT_6X6_250"), (mk["x"], mk["y"], mk["z"]))
                    if got is None:
                        log.warn(f"marker {mk['id']} not seen: using the map spot")
                    else:
                        seen = got[0]
                        corr = ff.corrected_final(target, (mk["x"], mk["y"], mk["yaw"]), seen)
                        d, a = ff.correction_size(target, corr)
                        if d > 0.5 or a > math.radians(25):
                            log.warn(f"the marker says the spot moved {d:.2f} m / {math.degrees(a):.0f} deg: too much "
                                     "to trust (wrong marker? AMCL lost?), using the map spot")
                        else:
                            log.info(f"marker {mk['id']} seen ({got[2]} sightings): final spot corrected by "
                                     f"{d * 100:.0f} cm / {math.degrees(a):.1f} deg")
                            target = corr
            cur = robot_pose()
            gap = f"{math.hypot(target[0] - cur[0], target[1] - cur[1]):.2f} m, " if cur else ""
            log.info(f"finish: from the staging spot to ({target[0]:.2f}, {target[1]:.2f}), {gap}without Nav2")
            straight_to(target, "finish")

        def straight_to(target, what, reverse=False):
            """Turn toward `target` (x, y, yaw), drive straight to it slowly, turn to its yaw (fountain_finish's
            FinishController). reverse: if the target is behind, back straight to it instead of turning round
            first. Never swerves: stops and exits if something stays in the way for 10 s."""
            ctrl = ff.FinishController(target, ff.FinishParams(v_max=args.finish_speed), reverse=reverse)
            t0, blocked_since = time.monotonic(), None
            while True:
                rclpy.spin_once(nav, timeout_sec=0.05)
                now = time.monotonic()
                if now - t0 > args.finish_timeout:
                    stop()
                    sys.exit(f"{what} timed out after {args.finish_timeout:.0f} s")
                cur = robot_pose()
                if cur is None or not scan or now - scan["t"] > 0.5:
                    stop()
                    continue
                pts = np.c_[scan["r"] * np.cos(scan["a"]), scan["r"] * np.sin(scan["a"])]
                v, w, state = ctrl.step(cur, pts)
                if state == "done":
                    stop()
                    return
                if state.startswith("blocked"):
                    stop()
                    blocked_since = blocked_since or now
                    log.warn(f"{what} {state}, waiting for it to clear", throttle_duration_sec=2.0)
                    if now - blocked_since > 10.0:
                        sys.exit(f"{what} stopped: {state[9:]}. Not squeezing past it.")
                    continue
                blocked_since = None
                drive(v, w)
                log.info(f"{what} {state:5s} {math.hypot(target[0] - cur[0], target[1] - cur[1]):.2f} m to go",
                         throttle_duration_sec=1.0)

        def travel(goal, pts, timeout):
            """Drive the planned route `pts` to `goal` (Nav2 plans; our avoidance or Nav2 drives), then
            the finish step (a fountain with a `final` spot) or turn to the goal's heading."""
            start = time.monotonic()

            if args.controller == "nav2":
                drive_nav2(goal, start, timeout)
            else:
                p = dict(DEFAULTS, max_v=args.max_v)
                i0 = 0
                turn_dir = 0
                watch = ProgressWatch()
                stuck_count = 0
                backup_until = 0.0
                handover = False
                while True:
                    rclpy.spin_once(nav, timeout_sec=0.05)
                    now = time.monotonic()
                    if now - start > timeout:
                        stop()
                        sys.exit("timed out")
                    cur = robot_pose()
                    if cur is None or not scan or now - scan["t"] > 0.5:
                        stop()  # no pose or no fresh lidar: don't drive blind
                        log.warn("paused: " + ("no map -> base_link pose" if cur is None else
                                               f"no fresh lidar on {args.scan_topic}"), throttle_duration_sec=2.0)
                        watch.anchor = None   # don't count the pause as being stuck
                        continue
                    x, y, yaw = cur
                    to_goal = math.hypot(goal["x"] - x, goal["y"] - y)
                    if to_goal < args.arrive_tol:
                        stop()
                        break

                    i0, off_path = closest_index(pts, x, y, i0)
                    if off_path > args.replan_dist:
                        log.info(f"{off_path:.1f} m off the path, replanning")
                        new = plan_to(goal)
                        if new is not None:
                            pts, i0 = new, 0
                            continue

                    # stuck: not moving, or not getting closer along the path
                    why = watch.update(now, x, y, yaw, path_length(pts[i0:]) + off_path)
                    if why:
                        stuck_count += 1
                        if args.handover_after > 0 and stuck_count >= args.handover_after:
                            log.warn(f"stuck {stuck_count} times ({why}); backing up, then handing the rest of "
                                     "the drive to Nav2's own controller")
                            # Nav2's controller won't start with an obstacle right in front ("collision ahead")
                            end = now + 1.5
                            while time.monotonic() < end and rear_min(scan["r"], scan["a"]) >= p["rear_stop"]:
                                drive(-0.08, 0.0)
                                rclpy.spin_once(nav, timeout_sec=0.05)
                            stop()
                            handover = True
                            break
                        log.warn(f"stuck ({why}), backing up and replanning [{stuck_count}]")
                        backup_until = now + 1.5
                        turn_dir = 0
                        new = plan_to(goal)
                        if new is not None:
                            pts, i0 = new, 0

                    if now < backup_until:  # stuck recovery: back up (unless something is behind)
                        if rear_min(scan["r"], scan["a"]) < p["rear_stop"]:
                            backup_until = 0.0
                        else:
                            drive(-0.08, 0.0)
                            continue

                    lx, ly = lookahead_point(pts, i0, x, y, args.lookahead)
                    v, w, state, front, turn_dir = decide(scan["r"], scan["a"], heading_to(lx, ly, x, y, yaw),
                                                          p, turn_dir)
                    if 1e-3 < abs(v) < args.min_v:
                        v = math.copysign(args.min_v, v)
                    drive(v, w)
                    log.info(f"{state:20s} front={front:.2f} m  to goal={to_goal:.1f} m", throttle_duration_sec=1.0)
                if handover:
                    drive_nav2(goal, start, timeout)

            # ----- 5. the last bit without Nav2 (fountains with a `final` spot), or face the fountain -----
            if "final" in goal and args.finish != "none":
                finish(goal)
            else:
                end = time.monotonic() + 15.0
                while time.monotonic() < end:
                    rclpy.spin_once(nav, timeout_sec=0.05)
                    cur = robot_pose()
                    if cur is None:
                        continue
                    err = wrap(goal["yaw"] - cur[2])
                    if abs(err) < math.radians(6):
                        break
                    drive(0.0, max(-0.6, min(0.6, 1.2 * err)) if abs(err) > 0.3 else math.copysign(0.3, err))
                stop()
            log.info(f"arrived at '{goal['name']}'")

        def come_back(goal):
            """--wait at the fountain, then --return-to: back out of the nook (if the fountain has a final
            spot) the way the finish step came in, then drive back like the way there."""
            if args.wait > 0:
                log.info(f"staying at '{goal['name']}' for {args.wait:.0f} s")
                stop()
                spin_for(args.wait)
            if args.return_to is None:
                return
            if not ask("Drive back to the start now?"):
                sys.exit("Not driving back. The robot stays at the fountain.")
            if "final" in goal and args.finish != "none":
                cur = robot_pose()
                if cur is not None:
                    out = math.atan2(goal["y"] - cur[1], goal["x"] - cur[0])
                    log.info("backing out of the nook to the staging spot, without Nav2 (in reverse: no turning "
                             "round in the nook)")
                    straight_to((goal["x"], goal["y"], out), "backing out", reverse=True)
            hx, hy, hyaw = args.return_to
            home = {"name": "start", "x": hx, "y": hy, "yaw": hyaw}
            route = plan_to(home)
            if route is None:
                sys.exit(f"Nav2 found no path back to the start ({hx:.2f}, {hy:.2f}): is the start in a keep-out "
                         "zone, or is something blocking the way?")
            length = path_length(route)
            timeout = 120.0 + 3.0 * length / max(args.max_v, 0.05)
            log.info(f"going back to the start ({length:.1f} m away, giving up after {timeout:.0f} s)")
            travel(home, route, timeout)

        travel(goal, pts, args.timeout)
        come_back(goal)
    except KeyboardInterrupt:
        pass
    finally:
        if relay:   # Nav2 was driving: cancel its goal, or its controller keeps going after Ctrl+C
            try:
                nav.cancelTask()
            except Exception:
                pass
        stop()
        spin_for(0.2)
        nav.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
