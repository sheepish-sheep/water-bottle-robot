# Running the bottle pickup on the real Stretch

A checklist for the real demo: Stretch finds the team bottle on a table, drives up to it,
picks it up and checks that it's holding it. Everything here was validated in MuJoCo with the
same nodes and the same bottle file (`scripts/run_pickup_ros_sim.sh` with `BOTTLE=bottle.yaml`).
Nothing has run on the real robot yet, so do the stages in order.

## 1. Make the bottle (once)

The robot looks for a **specific bottle**, described in [`config/bottle.yaml`](../config/bottle.yaml):

| Where (above the bottom) | What | Why |
|---|---|---|
| 13.4–19.4 cm | a **6 cm green band** all the way around (matte tape or paper) | the head camera finds it from up to ~2.5 m, and watches it rise to check the grasp. It must stay **above the fingers** |
| centered at 11 cm | a **ring of six 1.8 cm ArUco markers** (`DICT_4X4_50`, IDs 10–15) | the gripper camera gets an exact position during the final approach |
| 10.8 cm | where the fingers close | 40% of the height |

The bottle itself: a straight-sided cylinder about 4.7 cm wide and 27 cm tall (20 cm of
straight body), light enough for the gripper (it weighs 60 g in the sim; try empty first).

1. Measure your bottle. If it differs, copy `config/bottle.yaml`, edit it (diameter, height,
   body_height, and the heights of the band and markers), and check it:

   ```bash
   ros2 run water_bottle_robot bottle_profile my_bottle.yaml --sheet markers.pdf --side-view side.png
   ```

   It prints the settings and any `PROBLEM:` lines: markers that don't fit around it, a band
   under the fingers, markers too curved to read. Fix those first.
2. Print `markers.pdf` at **100% scale** (no "fit to page") and check the 5 cm bar with a ruler.
3. Cut the marker strip on the dashed line. Wrap it around the bottle with the edges vertical
   and tape only the white margin; the ends almost meet. Use the spares if one gets damaged.
4. Put the green band on. A pure, matte green that isn't elsewhere in the room works best. If
   the room has green things, pick another color and set `band.hue` (OpenCV hue, 0–180).

## 2. Put the code on the robot (once per update)

The robot's clone is at `~/ament_ws/src/water-bottle-robot`. This work is on the
`bottle-pickup` branch, so push it from the VM first, then on the robot:

```bash
cd ~/ament_ws/src/water-bottle-robot && git fetch && git checkout bottle-pickup && git pull
cd ~/ament_ws && colcon build --packages-select water_bottle_robot && source install/setup.bash
ros2 run water_bottle_robot bottle_profile bottle.yaml        # the installed file loads, no PROBLEM lines
```

YOLO isn't needed for the band and the markers. If you use it (`head: yolo` in the file),
export an OpenVINO model on the robot with `export_detector`, and keep `"numpy<2"`.

## 3. Set up the scene

- A table **60–80 cm** high, with the bottle standing upright **8–18 cm from an edge** the robot
  can drive up to. It can be on any side: the robot maps the table and drives around it.
- The robot **1–2 m** from the table, facing anywhere, with **1.5 m clear around it**. Base
  moves are short: one curve of about a meter, or turning in place and driving straight.
- No other bottles in view, and nothing green in the room behind the table.
- Home the robot (`stretch_robot_home.py`) and make sure the run-stop is released. Keep a
  hand on the run-stop for every stage from 4.3 on.

## 4. Run it, one stage at a time

Terminal 1 on the robot starts everything that doesn't move (driver with odom, head camera
at 1280x720, gripper camera, and the localizer with the bottle file):

```bash
ros2 launch water_bottle_robot pickup_robot.launch.py            # bottle_file:=my_bottle.yaml for another bottle
```

Terminal 2 runs the stages with `scripts/robot_pickup.sh` (in the repo; `BOTTLE=` and `SPEED=`
env vars, default `bottle.yaml` and 1.0; `SPEED=0.5` for a cautious first run). Every stage that moves asks you to type `go` first:

| Stage | Command | Moves |
|---|---|---|
| 4.1 | `scripts/robot_pickup.sh check` | nothing: topics and rates, odom, homed/run-stop, where the bottle is |
| 4.2 | `scripts/robot_pickup.sh search` | travel pose, head scan, base turns in place |
| 4.3 | `scripts/robot_pickup.sh place` | + drives next to the bottle (one curve, velocity control) |
| 4.4 | `scripts/robot_pickup.sh reach` | + lift and arm to the bottle, gripper open, back |
| 4.5 | `scripts/robot_pickup.sh full` | the whole pickup |

The same thing by hand, if you need to start pieces separately:

```bash
ros2 launch stretch_core stretch_driver.launch.py mode:=position broadcast_odom_tf:=True   # A: driver + odom
ros2 launch stretch_core d435i_high_resolution.launch.py                                 # B: head camera, 1280x720
ros2 launch stretch_core d405_basic.launch.py                                            # C: gripper camera
ros2 run water_bottle_robot bottle_localizer --ros-args -p bottle_file:=bottle.yaml      # D: cameras -> bottle in odom
ros2 run water_bottle_robot pickup_ros --bottle bottle.yaml [--speed 0.5] [--stop-after search|place|reach] [--no-self-collision]
```

`broadcast_odom_tf:=True` is required: without it there's no `odom` frame, and `pickup_ros`
refuses to start.

**4.1 Perception only (nothing moves).** `check` first, then hold the bottle in front of each camera:

```bash
ros2 run rqt_image_view rqt_image_view /bottle/debug/head      # and /bottle/debug/gripper
ros2 topic echo /bottle/state                                  # where it thinks the bottle is, per camera
```

Put the bottle on the table and check `/bottle/state`'s position against a tape measure
(within ~3 cm from the head, ~1 cm from the gripper camera). `cameras.*.fps` shows each
detector's speed: the band and the markers both run well above 10 fps.

**4.2 Search** (the first stage that moves). At start it turns on stretch_body's
self-collision protection (`/self_collision_avoidance`; `--no-self-collision` to skip). Then
the travel pose: wrist **straight out along the arm** (never folded in), arm in, gripper
closed, lift so the fingertips are 0.85 m up (above table height). If the wrist starts folded
in (Hello Robot's stow), it is swung out once, with the arm out 10 cm first; after that the
wrist never swings again. Then the head searches like a person looks around: a quick look
where it points, then fast head jumps between still looks across the front (frames taken
while the head moves are blurred, so it only looks when still), then the base turns toward
the unseen back while the head keeps looking. A sighting is held for 1.2 s (longer while it
keeps being seen) before it counts. Expect 1–8 s to find a bottle anywhere around the robot.

**4.3 Place the base** (the base drives). It maps around the bottle, picks a grasp pose,
and drives there in one smooth curve (`PATH` in the log: its length, and any turn in place
at the ends), ending with the arm pointing at the bottle (`ARRIVED`: how far off). The curve
is driven by velocity: the driver switches to navigation mode for it and back to position
mode afterwards, also on Ctrl-C or an abort. It stops if odom stops updating or the base
slips 15 cm off the curve. If no curve is clear it falls back to turn, drive, turn (`ROUTE`).

**4.4 Reach without grasping.** The lift goes to the grasp height,
the arm extends to the bottle with the gripper open, then pulls back without closing.

**4.5 The full pickup.** `SPEED=1.0` (the default) is Hello Robot's normal speeds; the old 0.3 made STOW take 30 s.

Each run logs to `~/ament_ws/artifacts/pickup_real/` (`run_*.csv` from pickup_ros, `stage_*.log` from the script) (joints, efforts, phase over time).
Record a bag of the cameras for offline tuning:
`ros2 bag record /camera/color/image_raw /camera/color/camera_info /gripper_camera/color/image_rect_raw /gripper_camera/color/camera_info /tf /tf_static /stretch/joint_states`.

## What it does, and what to expect

`STOW` (travel pose: wrist straight, arm in, fingertips 0.85 m up) → `SCAN` (head only, still looks all the
way round; the base doesn't move) → `FIX` (the bottle's spot and the table's edge) → `PARK` (one lidar-checked
curve to alongside the edge) →
`PREPARE` (gripper opens, lift goes to the grasp height; the wrist is already straight) → `REACH` (one smooth extension, re-aimed by the cameras) →
`FINAL` (gripper camera confirms) → `GRASP` → `VERIFY` (lift 4 cm with the head held still on
the bottle; held if the head's own measurements rose with the gripper and the gripper's
effort is above its effort closed on nothing) → `LIFT` → `RETRACT` → `CARRY` (travel pose
with the bottle's bottom 0.85 m up). A miss backs off and retries, up to 3 times; a reach that ends up off the arm's line parks again (never a new search).
In the sim, a pickup takes about 80 s.

## Safety and if something goes wrong

- The robot stops on Ctrl-C, the run-stop, a driver error, or a joint that doesn't reach its
  goal in time. It refuses to start if it isn't homed or the run-stop is pressed.
- **"no odom -> base_link transform"**: the driver was started without `broadcast_odom_tf:=True`.
- **Stopped during place with "odom is ... s old" or "cm off the path"**: the base stopped
  itself (and is back in position mode). Check the driver is running and nothing pushed it.
- **"the driver didn't switch to navigation mode"**: the driver is busy or refused; nothing
  drove. Restart the stage.
- **"the localizer is tracking in 'base_link'"**: the localizer started before odom existed. Restart it.
- **Never finds it**: look at `/bottle/debug/head`. If the band isn't outlined, the hue range or
  the light is off (glossy tape reflects white). Try `band.min_saturation: 70`.
- **Found, but much too far away (and too low)**: the head's distance comes from the band's
  width, so if only part of the band is outlined it looks far off. A dark band (a deep green
  reads ~40 of 255 in brightness) needs `band.min_value: 30` (default 60). The team bottle's
  file already has it.
- **Lines up but misses by a few cm**: check `diameter` (the head's distance comes from the
  band's width) and the heights in the file.
- **"the cameras say it's not in the gripper"** after a good grasp: the band is under the
  fingers or the hand. Move it up.
