# Research: arm control, bottle search, precise base placement, fountain docking

Written 2026-12-05 for the Stretch SE3 (ROS 2 Humble, Ubuntu 22.04). Versions were checked
against the upstream repos and this VM's apt index on that date. Each section ends with a
recommendation.

Where we are now (see [bottle_pickup.md](bottle_pickup.md)):
- The arm uses joint-space position goals with hand-written orderings (`pickup_task.py`:
  `stow_for_driving`, `swing_wrist`, `prepare_arm`).
- Search is a head pan/tilt sweep plus 120 deg base turns, a color detector and debouncing
  (`search_sweep`, `search_grid`).
- Base placement is a grasp pose chosen on our own depth grid (`perception/occupancy.py`), then
  one Hermite curve followed with pure pursuit on odom (`manipulation/base_path.py`).
- Long trips use Nav2 through stretch_nav2 params (`launch/kitchen_nav.launch.py`,
  `navigation/go_to_fountain.py`).

---

## Q1a. End-effector control without self-collision or hitting the lift rail

### What exists for Stretch

| Option | Status on SE3 + Humble (Dec 2026) | Effort | Robustness | Speed |
|---|---|---|---|---|
| **stretch_body collision manager** ([`robot_collision.py`](https://github.com/hello-robot/stretch_body/blob/master/body/stretch_body/robot_collision.py), stretch_body 0.7.31, Feb 2026) | Works on SE3. **Off by default** (`robot.use_collision_manager: 0`). Turn it on in `stretch_user_params.yaml`, or at runtime with stretch_driver's **`/self_collision_avoidance` (std_srvs/SetBool)** service, which is already in our `stretch_core`. | Low: a config flag | It's a safety net, not a planner. A separate process checks link pairs using `stretch_urdf` collision meshes; when a pair is about to touch, it **stops** the joint moving in that direction. It doesn't route around anything. Hello says the models are coarse, so collisions are [still possible](https://docs.hello-robot.com/0.2/stretch-tutorials/stretch_body/tutorial_collision_avoidance). | No cost in normal moves; it can stop a move partway. |
| Same, SE3 pair list (`SE3_eoa_wrist_dw3_tool_sg3['collision_mgmt']` in [`robot_params_SE3.py`](https://github.com/hello-robot/stretch_body/blob/master/body/stretch_body/robot_params_SE3.py)) | Covers exactly our failure modes: fingertips vs **`link_lift`** (the rail), gripper/wrist vs `base_link`, gripper vs `link_head_tilt`, and gripper vs arm links. Rules per joint and direction: lift-down, arm-in, wrist yaw/pitch/roll. | | | |
| **HelloNode.move_to_pose** (`hello_helpers/hello_misc.py`) | What we use now: position-mode `FollowJointTrajectory`. `custom_contact_thresholds=True` adds per-joint effort limits, so a joint stops on contact. | None | No collision model. Contact stop only helps lift and arm. | Fast |
| **MoveIt 2** | `stretch_moveit2` is **gone** from `stretch_ros2` humble (package list checked). Hello staff, July 2024: "no near-term plans" for MoveIt2 integration ([forum](https://forum.hello-robot.com/t/moveit-for-stretch3-or-any-alternative-with-collision-checking/1043)); users report 0 controllers on Stretch 3 ([forum](https://forum.hello-robot.com/t/moveit-for-stretch-3/982)). | High: a new SRDF and controllers bridge, plus a virtual base joint | Unknown on SE3 | Slow on the NUC |
| **Whole-body IK**: [stretch_web_teleop `stretch_ik_control.py` + `pinocchio_ik_solver.py`](https://github.com/hello-robot/stretch_web_teleop/tree/master/stretch_web_teleop_helpers), [stretch_ai `pinocchio_ik_solver.py` / `simple_ik.py`](https://github.com/hello-robot/stretch_ai/tree/main/src/stretch/motion), [stretch_dex_teleop](https://github.com/hello-robot/stretch_dex_teleop) | Python + Pinocchio on a "specialized URDF" (virtual base translation, lift, arm, wrist). No self-collision checks. **stretch_ai was archived on 2026-11-13** (read-only). | Medium | Good for Cartesian gripper goals | Fast |
| **Joint-limit envelope** (our own) | What `pickup_task.py` does informally | Low | As good as the table of rules | Fastest |

Stretch is nearly Cartesian: lift = z, arm = reach, and base translation = along-heading. So
the IK for "gripper at a point, wrist straight" is closed form (we already do it in
`grasp_arm_for`). Pinocchio IK only helps if we want a tilted or yawed gripper pose. MoveIt
adds nothing the envelope can't do on this robot.

### Recommendation

1. **Keep joint-space moves, and turn the hand-written orderings into a small envelope
   table** checked before every goal. With the planned "wrist straight out, lift high" stow
   there are only a few rules:
   - Wrist yaw may leave its straight band (e.g. |yaw| > 0.3 rad) only if
     `arm >= ARM_SWING_MIN` (gripper clears the rail) **and** `lift >= LIFT_SWING_MIN`
     (clears the base).
   - Lift may go below `LIFT_LOW_OK` only with the wrist straight and `arm >= ARM_LOW_MIN`.
   - Order the moves: going up, lift first; going down, arm first. Turn the wrist last when
     leaving stow and first when returning.

   Measure the constants once in MuJoCo, with collision geoms on, by sweeping each joint, and
   unit-test the table: random start and goal pairs in the sim, then assert no
   gripper-to-mast or gripper-to-base contact.
2. **Turn on the stretch_body collision manager on the real robot as a second layer.** Call
   `ros2 service call /self_collision_avoidance std_srvs/srv/SetBool "{data: true}"` at task
   start, or set `use_collision_manager: 1` in `~/stretch_user/<robot>/stretch_user_params.yaml`
   on the robot. That is the team's call, and the stop behaviour needs a supervised test
   first. Treat a stop as "this ordering is wrong", not as normal flow:
   `stretch_robot_collision_visualizer.py` (stretch_body tools) shows the models. It does
   nothing in MuJoCo, so the sim still needs the envelope test.
3. Use `custom_contact_thresholds` on lift-down and arm-out moves near the table. A table
   bump then stops the move instead of stalling.
4. Skip MoveIt 2. Keep Pinocchio IK in reserve, only if we ever need a non-straight wrist.

---

## Q1b. Searching for the bottle with the pan/tilt head and the base

### Camera numbers to plan with

- The head D435i is mounted sideways, so the upright image covers **~42 deg across × ~69 deg
  up-down**. At 1280×720 the upright image is 720 px wide over 42 deg, so
  f ≈ 360 / tan(21°) ≈ **940 px**. A 4.7 cm bottle is ~22 px wide at 2 m and ~30 px at
  1.5 m (on 424×240: ~10 px).
- SE3 head servos ([robot_params_SE3.py](https://github.com/hello-robot/stretch_body/blob/master/body/stretch_body/robot_params_SE3.py)): default profile 3 rad/s, 8 rad/s²; "slow" 1 rad/s.
  A 0.6 rad saccade takes ≈ 2·√(0.6/8) ≈ **0.55 s** (limited by acceleration).
- The D435(i) RGB sensor has a **rolling shutter** and auto-exposure runs long indoors
  (RealSense staff: blur shows up for motion "faster than a waving hand";
  [thread](https://support.realsenseai.com/hc/en-us/community/posts/360036210733/comments/360009002374)).

### Saccade-and-fixate vs continuous sweep

Blur in pixels ≈ f · ω · t_exp. To keep a ~22 px bottle detectable, keep blur at about 4 px
or less, so ω · t_exp ≤ 0.004 rad.

| | Continuous sweep | Saccade and fixate |
|---|---|---|
| Speed limit | Auto-exposure indoors (~20–33 ms): ω ≤ **0.15 rad/s** (9°/s). Manual exposure 8 ms: ω ≤ 0.5 rad/s. | None while moving; you discard those frames |
| 200 deg of pan | ~23 s at 0.15 rad/s | 6 fixations × (0.55 s move + 0.45 s dwell) ≈ **6 s** |
| Debounce (3 frames at 15 Hz) | Object must stay in view ~0.2 s: fine | Fits inside the dwell |
| TF / timestamp error | The head moves during exposure and TF lookup, so 3D points smear | Head is still: clean poses |
| Published practice | — | funmap `HeadScan`: **0.5 s settle** after each head move, then 10 clouds at 1/15 s ([mapping.py](https://github.com/hello-robot/stretch_ros2/blob/humble/stretch_funmap/stretch_funmap/mapping.py)). stretch_ai `update()`: blocking `head_to`, then **0.1 s** sleep before each frame ([robot_agent.py](https://github.com/hello-robot/stretch_ai/blob/main/src/stretch/agent/robot_agent.py)). |

**Use saccade and fixate.** Move at the default profile. Accept frames only once
`joint_states` velocity is ~0 **and** the image stamp is later than that moment. Expect
about 0.3 s of settle, then about 3 frames. Discard frames taken while the head moves; that
is cheaper than tuning exposure. If you sweep continuously anyway, set manual RGB exposure
(librealsense RGB exposure units are 100 µs, so `rgb_camera.exposure: 80` ≈ 8 ms, with gain
raised) and stay at or below 0.3 rad/s.

### How Hello Robot's code looks around

- **funmap** ([funmap.py `perform_head_scan`](https://github.com/hello-robot/stretch_ros2/blob/humble/stretch_funmap/stretch_funmap/funmap.py)):
  - Tilt is fixed at −0.8 rad. Pan runs from −3.6 to 1.45 rad in 7 steps (5 in `fast_scan`),
    plus one "look at self" view at tilt −1.2.
  - Then the **base turns 70°** and scans again to fill the **mast blind spot**.
  - Its scans are for mapping, about 20–30 s each.
- **stretch_ai** ([robot_agent.py](https://github.com/hello-robot/stretch_ai/blob/main/src/stretch/agent/robot_agent.py), [default_planner.yaml](https://github.com/hello-robot/stretch_ai/blob/main/src/stretch/config/default_planner.yaml)):
  - `rotate_in_place()` turns the base in `in_place_rotation_steps: 8` (45° steps), with a
    frame after each.
  - The optional head sweep: 11 pans in 30° steps at tilt −45°, 0.1 s after each move.
  - `sweep_head_on_update: False` by default: **they rely on base rotation, not head sweeps**.
    The repo was archived 2026-11-13.

### Priors: table heights and one tilt row

- Head camera height is ≈ 1.3 m (check `camera_color_optical_frame` z in TF). A table top at
  h appears at depression angle atan((1.3 − h)/d).
- With 69° vertical coverage centred at **tilt ≈ −25°**, the view spans −59.5° to +9.5°.
  That covers a 0.74 m desk top from ~0.35 m outward, a 0.91 m counter from ~0.25 m, and a
  0.45 m coffee table from ~0.5 m.
- **So one tilt row covers every common table height**; the second and third rows in
  `search_grid` mostly cost time. Keep a −50° row only for a bottle within ~0.5 m.
- Typical heights: desk/table 0.71–0.76 m, kitchen counter 0.91 m, coffee table 0.40–0.46 m.
- **Use depth as the prior.** In each fixation, find horizontal surfaces 0.35–1.1 m high in
  the depth image. That is cheap: our `LocalMap` already bins points by height. Then:
  - Look for the bottle only on those surfaces.
  - Crop the 1280×720 frame to the strip just above each surface and run YOLO at 320 on the
    crop. A bottle at 2 m becomes ~3× more pixels than on a full downscaled frame.

### Active search / next-best-view

| Approach | Use here? |
|---|---|
| Fixed raster (current) | Simple. Wastes rows (see above). |
| **Greedy NBV on a surface prior**: score each candidate (pan, base yaw) by *unseen table-top area in view* ÷ *time to get there* (head move plus base turn), take the best, repeat. Literature: Ye & Tsotsos, ["Sensor planning for 3D object search"](https://doi.org/10.1006/cviu.1998.0736) (CVIU 1999); Aydemir et al., ["Active visual object search in unknown environments using uncertain semantics"](https://doi.org/10.1109/TRO.2013.2256686) (T-RO 2013); [Semantic Linking Maps](https://arxiv.org/abs/2006.10807) (IROS 2020). | **Yes, light version.** About 50 lines on our grid: keep a "seen" mask for cells at table height and pick the next view by gain per second. |
| Learned / LLM semantic search (stretch_ai, OK-Robot) | Overkill for one room |

### Recommendation

1. Use **one tilt row at about −25°**, saccade and fixate, with **pan steps of 35°** (7°
   overlap with the 42° view). Dwell is "settled, then 3 frames", about 0.45 s.
2. **Order the views by NBV gain per second, not a fixed raster**, and stop as soon as the
   debounced detection confirms.
3. Rotate the base when the remaining unseen surface is behind the mast. Use about **±90–120°
   turns**, as now, and check the angles against the pan range and the mast blind spot
   (funmap needs 70°).
4. Add the table-surface ROI crop for YOLO at range; it is the biggest win for small
   bottles. Keep `d435i_high_resolution.launch.py` for searching.

---

## Q1c. Driving smoothly to a precise pose next to a table

### Nav2 on Humble: what is actually installed here

Checked with `apt-cache policy` on 2026-12-05. Nav2 is 1.1.20.

| Component | Humble | Fit for Stretch (diff drive, arm on the right side) |
|---|---|---|
| NavFn (stretch_nav2 default) | yes | Grid paths with corners; fine for staging |
| **Smac Hybrid-A*** | installed | Curvature-limited paths. `motion_model_for_search: REEDS_SHEPP` lets it reverse. Set `minimum_turning_radius` ~0.3 m. |
| **Smac State Lattice** | installed | Ships diff-drive primitive files (`lattice_primitives/.../diff`) with in-place turns. Arguably the best match for diff drive. |
| **Regulated Pure Pursuit** | installed | What our kitchen sim uses. It tracks well, but `use_rotate_to_heading` and `allow_reversing` can't both be on. |
| **MPPI** | installed | Smoothest, but heavy on CPU. Our VM struggles even with DWB (see `kitchen_nav.launch.py`). Only for the robot's NUC. |
| **Graceful controller** ([docs](https://docs.nav2.org/jazzy/configuration_and_development/configuration_guide/controller_plugins/configuring_graceful_motion_controller/)) | **available as `ros-humble-nav2-graceful-controller` 1.1.20** (not installed) | Park & Kuipers smooth control law: converges to a pose with heading. Humble parameters: `k_phi` 3.0, `k_delta` 2.0, `beta` 0.2, `lambda` 2.0, `v_linear_max` 0.5, `slowdown_radius` 1.5, `initial_rotation`, `final_rotation`, `allow_backward`, `motion_target_dist` 0.6. |
| Rotation Shim | installed | Turns in place first, then hands off to RPP |
| Goal checker | `SimpleGoalChecker` (`xy_goal_tolerance`, `yaw_goal_tolerance`, `stateful`) | stretch_nav2 uses 0.25 / 0.25 |

### stretch_nav2

`~/ament_ws/src/stretch_ros2/stretch_nav2/config/nav2_params.yaml`:
- AMCL and a map-frame global costmap.
- `robot_radius: 0.22`, which misses the back of the base: our launch already fixes this
  with the measured rectangle.
- DWB, and a 3×3 m rolling local costmap in `odom`.
- `navigation_launch.py` (no map server, no AMCL) is the right entry point for odom-only use.

### Nav2 in `odom` with no prebuilt map

Run `stretch_nav2/launch/navigation_launch.py`, not bringup, with these overrides:

```yaml
bt_navigator:            {ros__parameters: {global_frame: odom, robot_base_frame: base_link}}
behavior_server:         {ros__parameters: {global_frame: odom}}
global_costmap:
  global_costmap:
    ros__parameters:
      global_frame: odom
      rolling_window: true          # moves with the robot
      width: 8                      # m; staging goals must fall inside (goal ≤ ~4 m away)
      height: 8
      resolution: 0.05
      track_unknown_space: true     # unknown stays unknown (default false = free)
      footprint: "[[0.125, 0.275], [0.125, -0.29], [-0.33, -0.29], [-0.33, 0.275]]"
      plugins: [obstacle_layer, inflation_layer]   # (+ static_layer below if feeding our grid)
planner_server:
  ros__parameters:
    GridBased:
      plugin: nav2_smac_planner/SmacPlannerHybrid
      motion_model_for_search: REEDS_SHEPP
      minimum_turning_radius: 0.30
      allow_unknown: true
      tolerance: 0.25
      max_planning_time: 2.0
```

Notes:
- With no map, the global costmap remembers only what the lidar has seen within the window.
  That's enough for 1–4 m staging trips, not for whole-building routes; those keep the map
  and AMCL.
- The lidar sits ~0.2 m up and sees **table legs, not the table top**. Add a
  `VoxelLayer`/`ObstacleLayer` source with the head depth cloud (decimated,
  `min_obstacle_height: 0.05`, `max_obstacle_height: 1.6`), or feed our grid (next
  section). Otherwise footprints overlap the table edge.

### Feeding our own OccupancyGrid into a costmap

| Way | How | Pros / cons |
|---|---|---|
| **`StaticLayer` on a live topic** | `static_layer: {plugin: nav2_costmap_2d::StaticLayer, map_topic: /bottle/obstacles, map_subscribe_transient_local: true, subscribe_to_updates: false}` | Checked in [Humble `static_layer.cpp`](https://github.com/ros-navigation/navigation2/blob/humble/nav2_costmap_2d/plugins/static_layer.cpp): in a **rolling** costmap it looks up TF from the grid's `header.frame_id` to `global_frame` and copies cell by cell, so an `odom`-frame grid works. **It overwrites** the cells it covers (unless `use_maximum`), so list it **first**. Each new message replaces the whole layer; that's fine for 150×150 at 1–2 Hz. The QoS must match: publish transient-local, or set the flag false. Use −1 for unknown and 100 for lethal (trinary). Our grid's erasure of the bottle and the robot carries over. |
| `ObstacleLayer` on our filtered points | Publish the filtered depth points (bottle and robot already removed) as `PointCloud2`; set `observation_sources` with `marking: true, clearing: true` | Native raytrace clearing and decay. More bandwidth. |
| A custom costmap layer plugin (C++) | | Not worth it here |

### Recommended two-stage design

```
 (far)  Nav2: NavigateToPose(staging)  ──►  (≤ ~0.8 m)  our base_path: Hermite + pure pursuit  ──►  grasp pose
         odom frame, rolling costmap,                       on our LocalMap, with a closed-loop final
         Smac Hybrid / RPP, loose tolerance                 creep along heading (+ arm absorbs lateral)
```

1. **Pick the grasp pose first** (`plan_base_pose`, unchanged). Define the **staging pose**
   **0.6–0.8 m back along the grasp heading** (the table edge direction), with the same
   heading. This is Nav2's docking-server pattern: `staging_x_offset` defaults to −0.7 m.
   The final leg is then nearly a straight drive along the table edge: the easiest case for
   both the Hermite curve and diff drive. If staging is blocked, try the reverse heading,
   which means backing in.
2. **Stage 1, Nav2, only when the staging pose is more than ~1 m away.**
   - Use `SimpleGoalChecker` with `xy_goal_tolerance: 0.10`, `yaw_goal_tolerance: 0.15`,
     `stateful: true`.
   - RPP: `use_rotate_to_heading: true`, `rotate_to_heading_min_angle: 0.6`,
     `desired_linear_vel: 0.25`, `approach_velocity_scaling_dist: 0.6`,
     `use_collision_detection: true`.
   - Or Graceful with `final_rotation: true`.
   - Staging doesn't need to be precise; stage 2 absorbs ±10 cm and ±10°.
   - **Don't run both Nav2 and our follower on `/stretch/cmd_vel` at once:** cancel the Nav2
     goal first. `go_to_fountain.py` already uses this pattern.
3. **Stage 2, ours.** Re-survey with the head (the table is now close and in view), re-plan
   the grasp pose on the fresh `LocalMap`, and run `plan_smooth_path` + `follow_path`. Finish
   with the existing creep and turn. Two improvements:
   - **Converge with the Park–Kuipers control law** (the Graceful controller's law; a few
     lines of math, [paper](https://web.eecs.umich.edu/~kuipers/papers/Park-icra-11.pdf))
     instead of separate creep and turn. It lands on (x, y, θ) together and doesn't wiggle.
   - **Use Stretch's geometry.** The arm is perpendicular to the heading. An error *along*
     the heading is a pure base translate. An error *across* it (toward the table) is
     absorbed by arm extension. Only **yaw** must be exact: at 0.5 m reach, 2° of yaw ≈
     1.7 cm. So stop the curve at ±3 cm / ±2°, fix along-heading with a translate, and let
     the reach handle the rest. The current reach step already does part of this.
4. Tolerances to target: stage 2 within ±1.5 cm along the heading and ±1.5° yaw. Across the
   heading, ±5 cm is fine (the arm covers 0.30–0.37 m).

---

## Q2. Final approach to the water fountain (from ~1–2 m)

The goal is to finish with the arm side facing the fountain, the base parallel to the wall,
and the bottle mouth under the spout. As with the table, along-wall error is a base
translate, distance to the wall is arm extension, height is the lift, and **yaw is the
critical quantity**.

### Options

| Approach | Humble status | Accuracy (expected) | Effort | Notes |
|---|---|---|---|---|
| **opennav_docking** ([repo](https://github.com/open-navigation/opennav_docking)) | **Binary `ros-humble-opennav-docking` 0.0.2** (apt candidate here). The `humble` branch is the Humble line; the repo was archived 2026-11-19, and development moved into Nav2 as `nav2_docking` (Jazzy+). The Humble `plugins.xml` has only **`SimpleChargingDock`** (no `SimpleNonChargingDock`). | Docking ends when the base is within `docking_threshold` (0.05 m default) of the dock pose: **distance only, no yaw check**. | Medium: params, a dock database, a `detected_dock_pose` publisher, and a local costmap (or `controller.use_collision_detection: false`) | Works as a non-charging dock with `use_battery_status: false`, since `isCharging()` then returns `isDocked()`. Set `use_external_detection_pose: true` and feed a tag pose. `external_detection_translation_x/y` and `rotation_*` turn the tag frame into the dock pose. Controller (Humble): `k_phi` 2.0, `k_delta` 1.0, `v_linear_max` 0.25, `slowdown_radius` 0.25. `DockRobot.navigate_to_staging_pose: false` skips Nav2. The binary may lag the branch (e.g. `dock_backwards`); build from source if a parameter is missing. |
| Nav2 docking server (`nav2_docking`) | Jazzy+ only; on Humble, use the above | same | | [Docs (Jazzy)](https://docs.nav2.org/jazzy/configuration_and_development/configuration_guide/core_servers/configuring_docking_server/) |
| Graceful controller as the final stage | Humble binary 1.1.20 | Pose with heading; the precision depends on the target pose | Low inside Nav2 | Needs a precise *target*, so it's still a perception problem |
| **ArUco via `stretch_core detect_aruco_markers`** | In our `stretch_core` | Uses depth: it fits a plane to the marker's depth pixels (SVD) and projects the corners onto it. Better orientation than PnP alone for markers > ~0.3 m away. | Low | `DICT_6X6_250`; marker size and name in `stretch_marker_dict.yaml` (ID 245 = `docking_station`, 88 mm). Publishes TF under `camera_color_optical_frame`. Hello's ROS 2 [align_to_aruco](https://docs-arch.hello-robot.com/0.3/ros2/align_to_aruco/) does a **one-shot** rotate–translate–rotate to 0.75 m from the tag (open loop). The ROS 1 autodocking demo was experimental and never ported ([forum](https://forum.hello-robot.com/t/convert-the-stretch-docking-code-to-ros2/1301)). |
| AprilTag with `apriltag_ros` | `ros-humble-apriltag-ros` 3.4.0 (apt) | Comparable to ArUco. Tag36h11 is more robust at grazing angles. | Low | No depth refinement; you'd add the plane fit yourself |
| Our own `perception/detection.py` ArUco | Already in the repo | Same as above. It already supports **an offset from the marker** (`aruco:20@0.12/dx,dy,dz`, the "mat" variation): exactly "spout relative to tag". | Lowest | Runs on the head and gripper cameras, fused by our Kalman tracker |
| Visual servoing (ViSP) | `ros-humble-visp` 3.7.0 library; ROS 2 wrappers thin | Sub-cm possible | High | Overkill: we control only 2–3 DOF (translate, yaw, arm). A 2-DOF image P-loop does the job. |
| **Depth wall-plane fit** (head D435i) | Our code (numpy RANSAC) | **Yaw ≲ 1°** from a 0.5 × 0.5 m wall patch; wall distance ±1 cm | Low | Can't tell where along the wall the spout is: pair it with a tag, or a spout detection |

### Recommendation for a 2-week project: tag + wall plane + our own base_path

Use **one ArUco marker (6×6_250, ~12–15 cm) taped on the wall beside the fountain** at
about head-camera-friendly height (0.9–1.2 m). Measure the spout offset from it once.
Detect it with our ArUco detector, using the offset spec to output the spout point; that
fuses with the tracker we already trust. Correct yaw with a **wall-plane fit**, and drive
with our existing **`base_path`** planner and follower. opennav_docking is the fallback, if
the team wants a stock ROS component; its control law is the same Park–Kuipers law
suggested above.

Why not opennav_docking first? On Humble it is archived and has only the charging-dock
plugin. Its success check ignores yaw, which is our critical quantity. It needs a costmap for
collision checks or the check turned off. Our follower already does closed-loop odom
tracking with stale-odom and off-path aborts.

#### Step by step

1. **Coarse arrival (existing).** `go_to_fountain` brings the robot to the recorded fountain
   pose ±0.3 m, facing roughly toward the fountain.
2. **Find the tag.** Head saccade to the stored bearing of the fountain (±40° pan around it),
   with the 1280×720 stream. Debounce: ≥5 detections, spread < 1 cm.
3. **Fit the wall.** RANSAC a vertical plane to head depth points within ±0.4 m of the tag,
   between 0.3 and 1.5 m high. Normal → wall yaw (σ ≲ 0.5°); distance → standoff. Check it
   agrees with the tag's own normal to within 5°, else re-look.
4. **Compute the fill pose** in `odom`:
   - Base heading = parallel to the wall, with the arm side toward it.
   - Base position: along the wall so that the arm's line passes under the spout; out from
     the wall at `standoff = spout_depth + arm_retracted_reach + 0.30 m`, so the arm extends
     ~0.3 m.
5. **Drive.** `plan_smooth_path` + `follow_path` on a `LocalMap` from the same depth, ≤ 0.12
   m/s, then the Park–Kuipers or creep finish. Or reuse stage 2 of Q1c directly: it's the
   same problem as a bottle on a table.
6. **Re-measure at the pose.** Look again at the tag and the wall. Correct along-wall error
   with a pure translate (to ±5 mm), and correct yaw with a small turn if over 1°.
7. **Reach.** Lift so the bottle mouth is ~3 cm below the spout, then extend the arm to the
   computed reach.
8. **Final visual check with the gripper D405.** Detect the spout, or a small second tag
   under it. Run a 2-DOF P-loop: image x error → base translate, depth error → arm. Stop
   when the error is under 5 mm, or after 3 tries.
9. Filling itself is out of scope here. It must be closed-loop and needs the instructor's
   approval before real water.

#### Expected accuracy (error budget, 1σ)

| Source | Along wall | Toward wall | Yaw |
|---|---|---|---|
| Tag position, head camera at ~1 m, 1280×720 | 5–10 mm | 5–10 mm (depth-refined) | 1–3° (tag alone) |
| Wall-plane fit | — | 5 mm | ≲ 0.5–1° |
| Base finish (odom over < 1 m; translate after re-look) | 5 mm | absorbed by arm | 0.5–1° |
| Yaw → offset at 0.3 m arm extension | 0.3 m · sin(1°) ≈ 5 mm | | |
| Arm/lift encoders | — | 2–3 mm | — |
| **Total, without step 8** | **~1–1.5 cm** | **~1 cm** | |
| **With step 8 (D405 close-up)** | **~3–5 mm** | **~3–5 mm** | |

A typical bottle mouth is ~2.5–3 cm across, so step 8 is what makes it reliable.

#### Testing in MuJoCo

- **Scene.** Add a "fountain" to the pickup scene: a wall box, a basin box, a spout cylinder,
  and the **marker as a textured plane** (same 6×6_250 ID and size), the way
  `pickup_scene.py` already adds marked bottles.
- **Perception in the loop.** Render the head and gripper cameras and run the same
  detector, plane fit and tracker. The task sees only estimates, never ground truth.
- **Batch test** (pytest, timeout): start poses randomized 1–2 m from the fountain, ±40°
  heading, wall angle ±5°. Pass if the ground-truth bottle mouth is within **1.0 cm (xy)**
  of the spout axis in ≥ 9/10 trials, with no contacts (reuse `test/contact_replay.py`).
  Report the error histogram as PNG under `~/ros2_ws/artifacts/`.
- **Ablations:** tag only vs tag + plane; with and without step 8.
- The MuJoCo robot has no velocity control (see `bottle_pickup.md`), so either add a
  velocity path to the sim robot or test steps 5–6 in the ROS sim (`kitchen_sim.launch.py`,
  where `/stretch/cmd_vel` works).

#### Testing on the robot (safe staging; ask before any motion)

1. **No motion.** Tape the marker up. Run the localizer, print the computed fill pose and
   spout point, and check them with a tape measure from 3–4 start poses.
2. **Base only, arm stowed.** Run with `--stop-after place`, ≤ 0.1 m/s, a person on the
   run-stop. Log the final pose vs a floor tape mark.
3. **Arm, empty bottle, no water.** Tape a paper target (cross-hair) under the spout. Do the
   reach and the D405 check, then measure the offset of the mouth from the cross-hair. Repeat
   ×10.
4. **Mock fountain first** if the real one is in a corridor: cardboard with the same marker
   and a dowel "spout", in the lab.
5. Real water only after the instructor approves, with closed-loop fill detection.

---

## Summary of recommendations

| Item | Recommendation |
|---|---|
| Arm self-collision | Joint-envelope table + move ordering (unit-tested in MuJoCo), plus the stretch_body collision manager (`/self_collision_avoidance`) as a safety net on the robot. No MoveIt. |
| Bottle search | One tilt row at about −25°, saccade and fixate (move at 3 rad/s, accept frames after settle, about 0.45 s dwell), NBV order by unseen table area per second, base turns for the mast blind spot, YOLO on table-surface crops. |
| Precise table approach | Nav2 in `odom` (rolling costmap, Smac Hybrid/RPP, 0.10 m / 0.15 rad tolerance) to a staging pose 0.6–0.8 m back along the grasp heading, then our Hermite + pure pursuit with a Park–Kuipers finish. Fix along-heading by translate, across-heading by arm. |
| Fountain | ArUco beside the spout (offset spec) + wall-plane yaw + our base_path, re-look, then a D405 close-up 2-DOF check. Expect ~1 cm, or ~5 mm with the close-up. opennav_docking (Humble binary 0.0.2, `SimpleChargingDock`, `use_battery_status: false`) is the stock fallback. |
