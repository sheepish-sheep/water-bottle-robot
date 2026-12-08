# Navigation stage: get near with Nav2, then finish precisely

> **2026-12-08: the pickup no longer uses this.** It now assumes the bottle is near the edge of a table
> it can park beside (docs/bottle_pickup.md), so it never needs to get around a table; `pickup_ros` lost
> `--nav-action` / `--no-nav`. The pieces below (`navigation/approach.py`, `nav2_client.py`,
> `local_nav.launch.py`) are kept for the fountain.

Placing the base for a grasp normally takes ONE smooth curve to the grasp pose
(`manipulation/base_path.py`), followed on odom with base velocities. That only works when the curve
is clear. If the bottle is around or across a table, no curve is clear. The old fallback, one
turn-drive-turn route with a single waypoint (`occupancy.plan_base_route`), often finds nothing
either. The navigation stage fills that gap: Nav2 drives the robot to a **staging pose** from which
the curve can run. Then the task re-surveys and drives the curve.

The water fountain needs the same two steps: get within ~0.5-1 m with Nav2, then run a precise
final controller. So the pieces don't depend on the pickup.

## Pieces

| piece | what it does |
|---|---|
| `navigation/approach.py` | Pure Python. `choose_staging(grid, goals, robot_pose, can_finish)` picks the staging pose. Candidates sit 0.6/0.8/1.0 m back from each goal, along the way the final controller arrives (behind the goal when driving forward, in front when backing in), spread +-25/50 deg. Each candidate must have room to turn in place a full circle, with a 10 cm margin: Nav2 stops up to its tolerance away, at whatever heading its path ends with. It must be reachable on the map inflated by Nav2's planning radius (0.40 m, Dijkstra from the robot). It must also pass `can_finish(pose)`, which is checked last and lazily because it's slow. The cheapest candidate wins, by travel distance on the map plus off-axis and distance penalties. |
| `navigation/nav2_client.py` | `Nav2Client`: a NavigateToPose client with `start` / `status` / `cancel` / blocking `go(timeout)`. It cancels on timeout and on Ctrl-C. |
| `PickupRobot.navigate_to(x, y, yaw, xy_tol, yaw_tol, timeout)` | A generator that returns `(ok, reason)`. On the ROS robot (`pickup_ros.py`) it switches the driver to navigation mode (Nav2's controller publishes `/stretch/cmd_vel`). When Nav2 is done, it turns in place to the requested heading by velocity. It cancels the goal and switches back to position mode on every exit: done, timeout, stale odom, generator closed. `halt()` and the main loop's `finally` cancel too. `navigates` is True only when the Nav2 action server is up. |
| `pickup_task.place_base_mapped` | Plans the smooth curve. If none is clear and `robot.navigates` (and `cfg.nav_stage`), it calls `navigate_to_staging`. That stages for any clear grasp pose around the bottle, with `can_finish` = "`plan_smooth_path` finds a clear curve from here". Afterwards it looks back at the bottle, and `place_base`'s re-plan loop re-surveys and runs the curve. Robots without Nav2 keep the old turn-drive-turn fallback. |
| `launch/local_nav.launch.py` | Nav2 with no map, under the `local_nav` namespace (see below). |
| `scripts/run_local_nav_sim.sh` + `tools/local_nav_test.py` | Sim pass/fail test (below). |
| `tools/local_nav_video.py` | Video of a sim run: the recorded odom trace replayed in the same MuJoCo scene, next to the costmap (`~/ros2_ws/artifacts/nav_staging/local_nav.mp4`). |

## local_nav.launch.py

- Both costmaps are in **odom** and use rolling windows: global 8 m, local 4 m. There is no map
  server and no AMCL.
- Layers:
  - `bottle_layer`: a Nav2 `StaticLayer` on the live `/bottle/obstacles` topic. This is the head-depth
    grid from `bottle_localizer`. It is the only sensor that sees table tops: the lidar sees only the
    legs, and the mast would hit the top. On Humble the StaticLayer re-reads every new message and
    copies it into the rolling window. It needs `map_subscribe_transient_local: false`, because the
    localizer's publisher is volatile and a transient-local subscription gets nothing.
  - `obstacle_layer`: the lidar on `scan_topic`, default `/scan_filtered`. That's what stretch_nav2's
    laser filter publishes on the robot, and the MuJoCo driver publishes it too. `scan_topic:=''`
    drops this layer.
  - `inflation_layer`.
- Planner: Smac 2D. It plans with a 0.40 m circle around base_link (the farthest footprint corner + 2 cm; with 0.30 m the base's rear corner swung over the table top while turning, in the sim) (`approach.NAV_RADIUS`). The local
  costmap uses the `occupancy.FOOTPRINT` rectangle + 2 cm for RPP's collision check. Smac 2D on the
  rectangle alone would only keep its 0.12 m inscribed radius clear; that's the lesson from
  `kitchen_nav.launch.py`.
- Controller: Regulated Pure Pursuit at 0.2 m/s, inside nav2's Rotation Shim. The shim turns in place toward the path first when it points more than 45 deg away. Without it, RPP started facing away from a path that wraps around the table and orbited the goal.
- Goal tolerance: 0.15 m (at 0.10 the robot sometimes passed the goal 11-12 cm off on its arc around the table and orbited it), with the **heading not enforced** (`yaw_goal_tolerance` 3.15,
  `use_rotate_to_heading: false`). Humble's RPP turns to the goal heading once the *path's end*
  is within the goal checker's xy tolerance, but the checker measures to the *goal*, a few cm
  away. In the sim it then stopped 10-12 cm out and spun forever (3 of 5 runs before the change).
  So Nav2 only gets the robot near. `navigate_to` does the final turn in place, and the final
  controller does the precise part.
- Behavior tree: `config/local_nav_bt.xml`. It replans at 1 Hz. Its recoveries only clear the
  costmaps and wait, with no spin or back-up next to furniture the lidar can't see.
- Coexistence: everything is namespaced, so the action is `/local_nav/navigate_to_pose`. The class's
  map-based Nav2 (`parcs_stretch_nav2`) keeps its un-namespaced nodes and `/navigate_to_pose`. Both can
  run at once, but **only send a goal to one of them at a time**: both controllers publish
  `/stretch/cmd_vel`.

## On the real robot

```bash
# 1. as before (driver with the odom TF, cameras, localizer)
ros2 launch water_bottle_robot pickup_robot.launch.py bottle_file:=bottle.yaml
# 2. the lidar + its filter (publishes /scan_filtered). Skip it if parcs_stretch_nav2 / stretch_nav2
#    is already running them; without a lidar, use local_nav's scan_topic:=''
ros2 launch stretch_core rplidar.launch.py          # sllidar_node + the laser filter (/scan_filtered)
# 3. the local Nav2
ros2 launch water_bottle_robot local_nav.launch.py   # [scan_topic:=/scan_filtered]
# 4. the task: it finds /local_nav/navigate_to_pose by itself ("navigation stage: Nav2 at ..."),
#    --no-nav to turn it off
ros2 run water_bottle_robot pickup_ros --bottle bottle.yaml
```

The localizer's obstacle grid is an 8 m square around the **odom origin**. Restart the driver (or the
localizer) near the table if the robot has driven far since odom started. Long trips through the
building stay with `parcs_stretch_nav2` on its map (`go_to_fountain`). `local_nav` is only for the
last few meters.

Untested on the robot so far. First run: start everything, then send a short goal by hand
(`ros2 action send_goal /local_nav/navigate_to_pose nav2_msgs/action/NavigateToPose ...` with
frame `odom`, after switching the driver to navigation mode). Check RViz first: the
`/local_nav/global_costmap/costmap` should show the table top.

## The fountain phase

1. `go_to_fountain` (map Nav2) brings the robot into the fountain's room: a long trip, AMCL on the map.
2. A fountain detector gives the fountain pose in odom, which defines the final pose (x, y, yaw).
3. Call `choose_staging(grid, final_pose, robot_pose, can_finish, approach="forward")`.
   `can_finish` is the fill controller's own precondition, e.g. "a straight, clear line of < 1 m
   within 20 deg of the fountain's normal". `test_approach.py::test_generic_goal_forward_approach_stages_behind_it`
   is that case.
4. `robot.navigate_to(*staging.pose)` via `/local_nav`, then the precise alignment and the
   closed-loop fill.

## Tests and evidence

- `test/test_approach.py`: staging selection. It covers a bottle across a table (no curve from the
  start, staging on the far side, travel much longer than the straight line), reachability on the
  inflated map, a walled-in goal (None), the generic forward-approach goal, and candidate placement.
- `test/test_pickup_task.py::test_bottle_across_a_table_navigates_to_a_staging_pose_then_curves_in`:
  the fake robot's `navigate_to` walks the shortest path on the inflated map. The log reads
  NAVIGATE -> STAGED -> SURVEY -> PATH -> ... -> DONE. Without navigation, the old fallback finds no
  route here and fails cleanly (`test_without_navigation_the_old_route_still_runs`).
- `test/test_pickup_ros.py`: `navigate_to` switches modes and always cancels and switches back,
  including a generator closed mid-drive and `halt()`. `Nav2Client` is tested against a real
  in-process NavigateToPose server: success, timeout -> cancel, cancel while sending, no server.
- `scripts/run_local_nav_sim.sh`: the MuJoCo sim with a table (no kitchen), `local_nav`, and a goal
  on the far side of the table. It passes if Nav2 succeeds, the robot ends within 15 cm, and the base
  footprint never overlaps the table top. Results: `~/ros2_ws/artifacts/nav_staging/local_nav{.json,.png,_before.png}`. It passed 5/5 with the final settings, arriving in 32 s each time, 17-18 cm from the goal. The
  black disc in the PNG is our layer's table top, inflated; the lidar alone only sees the four legs.
  Before the final settings, the failures were: RPP spinning short of the goal (rotate-to-heading),
  orbiting the goal (0.10 m tolerance), and the rear corner swinging over the table top (0.30 m
  planning radius).
  The sim's head depth images are mostly NaN, so the test publishes the table top on
  `/bottle/obstacles` itself (`--truth-map`) through the same `LocalMap` -> `OccupancyGrid` code. The
  Nav2 side is real; the head-depth mapping is not exercised there.

## The gripper in Nav2's footprint (after merging with pickup-v2)

The pickup-v2 travel pose keeps the gripper straight out to the right at ~0.85 m (y down to
-0.52 m). Nav2's local costmap uses the base plus that gripper box (L-shaped footprint) and reads
`/bottle/obstacles_high` (only things above 0.80 m), the same split as our own planner: the
gripper may pass over a table top, not into a counter's side or a person. The global planner
keeps the 0.40 m circle on the full `/bottle/obstacles` grid, which keeps the base off table
tops; the lidar layer sees legs. Re-checked with `scripts/run_local_nav_sim.sh`: PASS, 33 s.
