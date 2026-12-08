# The whole trip: bottle → fountain → back (real robot)

The robot finds the bottle (on a table, or held out by a person), grabs it, drives to the WVH
water fountain, stays 5 s (standing in for filling it), drives back to where it started and,
with `--handover`, holds the bottle out until the person takes it.

**MOVES** = the robot moves: a hand on the run-stop, someone next to the robot.

## How the fountain part works

On the WVH map the fountain is in a nook behind a pink keep-out strip, so Nav2 can't plan into
it. The fountain entry in `~/.ros/water_bottle_robot/fountains.yaml` therefore has two spots:

```yaml
fountains:
- name: fountain
  x: 34.295        # STAGING spot at the nook's mouth: Nav2 + our avoidance drive here
  y: 17.685        # (0.53 m from the walls: room to turn toward the nook)
  yaw: -0.119
  final:           # where the robot was parked by hand: the FINISH step drives here without Nav2
    x: 35.22
    y: 17.15
    yaw: 2.244
```

The finish step (`navigation/fountain_finish.py`) turns toward the final spot, drives straight
to it at 8 cm/s and turns to face the fountain. It never swerves: if the lidar sees something in
its way for 10 s it stops and gives up. On the way back it backs out to the staging spot the same
way, then Nav2 + our avoidance drive to the start.

- `--finish map` (default): the final spot as saved.
- `--finish camera`: first the head camera finds an ArUco marker taped beside the fountain and
  corrects the final spot for AMCL's error. Needs the marker recorded once (below).

## Once: the fountain file

If `cat ~/.ros/water_bottle_robot/fountains.yaml` shows only `x: 35.22, y: 17.15` (no `final:`),
replace it with the yaml above (nothing moves):

```bash
cat > ~/.ros/water_bottle_robot/fountains.yaml <<'EOF'
fountains:
- name: fountain
  x: 34.295
  y: 17.685
  yaw: -0.119
  final:
    x: 35.22
    y: 17.15
    yaw: 2.244
EOF
```

Re-recording later: park at the fountain and run `go_to_fountain --add-here fountain`; answer `y`
when it offers the reachable spot, and the spot you're at is kept as `final` automatically. It
offers the closest spot at least ~0.5 m from the walls if there is one within 3 m (the first
recording's spot, (34.50, 17.84), was 0.28 m from a wall: no room to turn toward the nook). Or,
with the staging spot already saved: `go_to_fountain --add-final fountain`.

**Camera version, once:** print an ArUco marker (DICT_6X6_250, e.g. id 23, black square 14 cm),
tape it on the wall beside the fountain at about chest height, start the head camera (terminal 2
below), park at the fountain, then:

```bash
ros2 run water_bottle_robot go_to_fountain --add-final fountain --marker-id 23 --marker-size 0.14   # the head moves
```

## Every run

1. Terminal 1 (driver, lidar, map, AMCL, Nav2, RViz):
   ```bash
   source ~/ament_ws/install/setup.bash
   ros2 launch parcs_stretch_nav2 navigation.launch.py teleop_type:=keyboard
   ```
2. Terminal 2 (head + gripper cameras and the bottle finder; **not** a second driver or lidar):
   ```bash
   source ~/ament_ws/install/setup.bash
   ros2 launch water_bottle_robot pickup_robot.launch.py driver:=false lidar:=false
   ```
3. RViz: **2D Pose Estimate** where the robot really is (not in pink). The trip comes back here.
4. Terminal 3, a dry run first (prints the commands, nothing moves):
   ```bash
   source ~/ament_ws/install/setup.bash
   ros2 run water_bottle_robot fountain_trip --scenario table --dry-run
   ```
5. The trip (**MOVES**); it asks before each stage:
   ```bash
   ros2 run water_bottle_robot fountain_trip --scenario table               # bottle on a table
   ros2 run water_bottle_robot fountain_trip --scenario handoff --handover  # a person holds it out; hand it back at the end
   ```
   `--finish camera` uses the marker; `--yes` runs straight through (for the video once it works).

If a stage fails, the trip stops and prints how to rerun from that stage
(`--from fountain --start=X,Y,YAW`, with the `=`: a negative X is otherwise read as an option),
e.g. after fixing the robot's pose in RViz.

## Without RViz: start from the class launch's own pose (19, 19)

On the class map, the spinning global localization (`go_to_fountain` without `--localize`)
often settles in the wrong hallway or outside the building: the map counts the grey, unscanned
area as floor (`free_thresh` 0.25), so most of AMCL's guesses land outside the hallways. Instead,
start where AMCL already believes the robot is when the class launch starts: **(19, 19), facing
1.3 rad (74°)**. That's the upper hallway, ~0.4 m north of its south wall, just west of where the
long north-south hallway opens to the south (x 20-24), facing across the hallway. AMCL then tracks
the robot through the pickup and both drives, so nothing needs setting by hand.

1. Park the robot there, the bottle on a table nearby (within 2.8 m: the pickup's assumptions in
   [`bottle_pickup.md`](bottle_pickup.md)).
2. Copy the fountain file once: `cp ~/ament_ws/src/water-bottle-robot/config/fountains.yaml ~/.ros/water_bottle_robot/`
3. Terminal 1, a **fresh** start (AMCL starts at (19, 19) only when the launch starts):
   ```bash
   source ~/fountain_ws/install/setup.bash && source ~/ament_ws/install/setup.bash
   ros2 launch parcs_stretch_nav2 navigation.launch.py teleop_type:=keyboard use_rviz:=false
   ```
   No RViz means no Startup button: if `go_to_fountain` waits for `planner_server`, run
   `ros2 service call /lifecycle_manager_localization/manage_nodes nav2_msgs/srv/ManageLifecycleNodes "{command: 0}"`
   and the same for `/lifecycle_manager_navigation/manage_nodes`.
4. Terminal 2: `ros2 launch water_bottle_robot pickup_robot.launch.py driver:=false lidar:=false`
   (also the head camera's point cloud, which Nav2's planner waits for: without it `go_to_fountain`
   hangs at `Getting path...`).
5. Terminal 3 (**MOVES**): `ros2 run water_bottle_robot fountain_trip --scenario table`. It prints
   the start ((19.00, 19.00) and a warning that it's the class launch's built-in pose: expected
   here), picks the bottle up, drives to the staging spot outside the nook, finishes into the nook,
   waits 5 s, **reverses** out of the nook and drives back to the start.

## Notes

- The pickup's travel pose holds the wrist **straight out**: the trip runs `go_to_fountain
  --no-stow` (the normal stow would fold the wrist in and could knock the bottle) at 0.15 m/s.
  That wrist sticks out past the 0.27 m circle Nav2 plans with: watch the corners.
- Filling the bottle at the fountain is a separate, experimental step, not in the trip yet: once
  docked, `ros2 run water_bottle_robot fill_ros --present-only` (no water) and the staged plan in
  [`bottle_filling.md`](bottle_filling.md). The trip still just `--wait`s at the fountain.
- Not yet tried on the real robot: the finish step, the drive back, the camera version, the
  pickup with the class launch's driver. Tested in a 2D WVH simulator (perfect localization) and
  unit tests only.
