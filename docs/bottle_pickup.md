# Finding and picking up a water bottle (both cameras)

The robot searches for the bottle with its head camera, drives and turns to line it
up with the arm, then reaches closed-loop. The gripper camera refines the estimate
as it gets close. It grasps, checks that it really has the bottle, and lifts it.

Two halves, each swappable:

```
 head camera (D435i) ─┐                                         ┌─ search (head scan, base turns)
                      ├─ bottle_localizer ── /bottle/state ── pickup task ─┼─ place_base (one curve, on odom)
 gripper camera (D405)┘   detectors + tracker (odom)            ├─ reach (closed loop, both cameras)
                                                                └─ grasp + verify (gripper and/or vision), retry
```

| Piece | File | What it does |
|---|---|---|
| Detectors | `perception/detection.py` | YOLO in any backend (PyTorch / ONNX / **OpenVINO**), ArUco marker (on the bottle, a tag, or a mat beside it), color sleeve. Chosen by a spec string. |
| Upright views | `perception/views.py` | The head camera is mounted sideways. Each image is turned so "up" is up, using TF, before detecting. |
| Measurement | `perception/measure.py` | Turns one frame into one 3D point **plus its uncertainty**: from the marker, from the bottle's width, or from depth, but only when depth agrees, since clear plastic shows the wall behind it. |
| Tracker | `perception/localizer.py` | A Kalman filter in `odom` that fuses the cameras by their uncertainty. It rejects outliers and re-locks if the bottle really moved. |
| Localizer node | `perception/bottle_localizer.py` | Runs both cameras on their own threads, always the newest frame, converts through TF, and publishes `/bottle/state`. |
| Task | `manipulation/pickup_task.py` | The skills above. It talks to a `PickupRobot` (`robot_api.py`), so the sim and the robot run the same code. |
| ROS robot | `manipulation/pickup_ros.py` | The task on `stretch_driver`: head joints, base turns and drives, and TF-based head pointing. |
| Sim | `sim/pickup_sim.py`, `sim/mujoco_robot.py`, `sim/pickup_scene.py` | MuJoCo with **real perception in the loop**: it renders both cameras, runs the same detectors and tracker, and the task only ever sees the fused estimate. |

## Problem 1: the detector was too slow

`gripper_bottle_detector` ran yolov8n in PyTorch at YOLO's default 640 px input, at 2–3 fps
on the robot. Measured on the VM (4 ARM cores):

| Model | Backend | Input | fps |
|---|---|---|---|
| yolov8n | PyTorch | 640 | 0.8 (the old setup) |
| yolov8n | OpenVINO | 320 | 26 |
| yolo11n | ONNX Runtime | 320 | 42 |
| **yolo11n** | **OpenVINO** | **320** | **46**; 69 on a real 424×240 gripper frame |
| ArUco / color | OpenCV | any | ~1,500 |

- **Input size is most of it.** The gripper camera's frames are 424×240, and YOLO's
  640 pads them to 640×640: about 4× the work of 320.
- **OpenVINO** is Intel's inference runtime. The robot's Intel NUC 12 is what it's
  built for, and it can also use the NUC's Iris Xe graphics (`device=intel:gpu`).
- **INT8 quantization** adds little for nano models and costs accuracy, so try it last.

Everything above is on the VM. **Measure on the robot** (the robot's CPU is different,
so don't rely on these numbers):

```bash
pip3 install ultralytics openvino "numpy<2" "opencv-python<4.12"      # pins keep cv_bridge working
ros2 run water_bottle_robot export_detector --model yolo11n.pt --imgsz 320          # -> ~/models/...
ros2 run water_bottle_robot export_detector --benchmark yolo:$HOME/models/yolo11n_320_openvino_model \
    --topic /gripper_camera/color/image_rect_raw
ros2 run water_bottle_robot export_detector --benchmark yolo:yolo11n.pt@640 --topic /gripper_camera/color/image_rect_raw  # old speed, for comparison
```

`gripper_bottle_detector` now takes the same spec (`-p detector:=...`) and defaults to
yolo11n at 320.

## Problem 2: the logic was hard-coded

The fixed-spot handoff only reached to a spot you measured. Now:

1. **Search (`search_look`):** how a person looks around. The head first faces straight ahead at the search tilt (wherever a previous run left it), one still look there; then
   smooth head moves (0.8 rad/s) between still looks 0.6 s long, nearer side first
   (the camera blurs above ~0.2 rad/s, and faster jumps left the real robot's frames shaky), across the ~190°
   on the arm's side (pan −3.2 to +0.1 rad, centred on the arm), where a bottle can be reached
   without turning. Then the base turns ~180° (toward the side the head ended on) with the head
   still, and the head glances again at the views it hasn't covered. The turn is checked along the
   arc it sweeps: the base against the base lidar (`/scan_filtered`, all around and live;
   the head's map without it, which is blind right behind the base), the stowed gripper
   against tall obstacles on the head's map (the lidar's single plane at ~0.2 m can't see them); if blocked, it waits a moment for fresh data (a
   person walking past), then it turns the clearer way as far as is clear. If neither
   way is clear, the log says what stops each direction (`TURN_BLOCKED`), the map is saved
   (`map_*_turn_blocked.npz` in the log directory) and the head covers the rest of its own
   range instead (all but ~30° behind-left). One tilt row (−0.45 rad) covers tables of every common height, and the head never tilts
   below −0.6 rad while searching: lower, it only saw the robot and the floor beside it (false
   sightings). A low sighting is centred only as far as that allows. A sighting must keep being seen (3 more measurements at the same spot,
   measured with the head still on it, within 1.2 s, stretched up to 3.6 s while it keeps
   showing, or both cameras agreeing) before it counts. On the timed fake robot (one camera
   frame per step, nothing detected above 0.2 rad/s): 0.3–6 s on the arm's side, 15–18 s on the
   other side, mean 10 s (the old continuous sweep: ~27 s) (`test/test_search.py`). A
   gaze-held turn (`body_turn="stabilized"`: the base turns steadily while the head
   counter-rotates) is available but off: with position goals at 10 Hz the head steps and
   most frames blur. Before turning away, and before giving up, each rejected spot gets a
   second, 3 s look (a bottle ~2 m away that the detector only catches now and then looks like
   a one-frame false positive in the 1.2 s window); two more agreeing head measurements there
   count. From FOUND on, the head stays locked on the bottle's last known spot (odom) through
   turns and drives, except while mapping.
2. **Localize and place the base:** it waits for an estimate good to ~5 cm. If the
   bottle is already within comfortable reach (arm 0.22–0.38 m), it only turns. Otherwise
   it turns to face the bottle, drives, and turns to put the bottle on the arm's line.
   The head keeps tracking the bottle through all of it.
   **Which side to approach from:** the head camera's depth builds a small obstacle map
   (`perception/occupancy.py`, published as `/bottle/obstacles`). Anything 6 cm–1.6 m high
   counts; the bottle itself and the robot's own base and arm are erased. Before driving, the
   head surveys around the bottle for a few seconds. The planner tries approach directions all
   round the bottle (and arm extensions 0.30–0.37 m) and checks the base's footprint at the
   grasp pose (measured from the robot model: about 0.34 × 0.42 m).
   **How it gets there (`manipulation/base_path.py`):** one smooth curve, a cubic spline that
   leaves along the base's heading and arrives along the grasp pose's heading. That heading
   runs along the table edge (the arm points sideways), so the base arcs in beside the table.
   Candidates may also turn in place at either end (that's what a short sideways shift needs);
   turning in place costs more than curving, so it curves when it can. The footprint is checked
   every ~4 cm along the curve. The curve is followed closed-loop on odom (pure pursuit, then
   a creep and a turn to within ~1 cm and 2°) with base velocities: on the robot, the driver's
   navigation mode and `/stretch/cmd_vel`, back to position mode after every curve and on any
   stop. It stops if odom goes stale (> 0.3 s) or the base gets 15 cm off the curve. If no
   curve is clear (the bottle is on the far side of the table), the old route takes over:
   turn, drive straight, turn, with one waypoint around the table. Robots without velocity
   control (the MuJoCo sim robot) always use that route. A bottle on the far side of a table is reached from the far side. If
   the map shows nothing clear, the lidar decides: if the live scan shows turning to face the
   bottle and the strip to it clear (and the map no tall obstacle in the gripper's way), it
   drives straight; otherwise it stops and says so instead of pushing into the table.
   **Not seen after the drive:** at the grasp pose the stowed gripper sits between the head and
   the bottle, so the head often loses it right as it arrives. It goes on with the remembered
   spot (`REMEMBERED`); the reach then needs the gripper camera to see it before closing. Long trips
   across a room still belong to Nav2.
   **Travel pose:** wrist straight out along the arm, arm in, lift high: the fingertips (or
   the held bottle's bottom) at 0.85 m, above table and counter tops. The wrist never folds
   in, so it never swings near the lift's rail. The straight gripper sticks out to the right
   at that height; the obstacle map keeps a second layer of things above 0.80 m
   (`/bottle/obstacles_high`) and checks the gripper's box only against those, so the base may
   pass with the gripper over a table but not into a person or a shelf.
3. **Closed-loop reach, one smooth motion:** the reach acts on the gripper camera's own
   measurements when it has them, else on the estimate taken before the arm moved: up close the
   gripper hides part of the bottle from the head, and the head's estimate slid 11 cm on the
   robot. Without a gripper-camera view yet, the arm first goes out to 15 cm short of the grasp
   for one (`GRIPPER_LOOK`). Then the base fixes the side error and the lift goes to the grasp
   height, and the arm extends **in one continuous move** to 8 cm short of the bottle; every
   0.25 s the target is updated, and the motion profile simply carries on toward the new target
   (no stopping).
   At the pre-grasp the gripper camera dominates the fusion (its uncertainty is much
   smaller); a correction happens there only if the bottle is over 1.5 cm off, then one slow
   final approach. (`<video>_motion.png` next to each sim video plots the arm and base
   speeds.)
4. **Grasp and verify:** it closes, then lifts 4 cm with the head held still on the bottle,
   and compares evidence measured in this run only:
   - vision: the head camera's own measurements just after closing vs just after lifting.
     Held: they rose by at least half the lift and shifted < 5 cm sideways. Missed: they rose
     less than a quarter of it. (The old check compared the head after the lift with the
     fused estimate before it, which the gripper camera dominates. The fingers hide part of
     the bottle from the head, so that comparison was 5–7 cm off and 4–5 cm low on every real
     grasp: all three were reported as misses although they were fine.)
   - effort: the gripper's effort closed on the bottle vs closed on nothing (measured when it
     closes for the travel pose). The bendy fingers' *position* can't tell (−0.26 on the bottle
     vs −0.28 empty), but squeezing should take more effort. Effort can only *confirm* a grasp
     for now: closing to −80% on nothing also stalls (the fingertips press together around
     0%), so a small difference doesn't prove a miss. The 8-unit margin is a guess until the
     real numbers come in (`gripper_effort` in the run CSV); set `grip_effort_rejects` once
     they show a clear gap.
   Vision decides when it's clear; else effort; else the gripper's own holding sense; else
   it carries on as held and logs `UNVERIFIED`.
5. **Retry and re-plan:** a missed grasp backs off and starts again from base
   placement. If the bottle is lost or moves, the tracker re-locks, and the robot
   re-plans or searches again. It gives up cleanly after 3 tries.

Safety on the robot: it asks before moving; it refuses if not homed or the run-stop is
pressed; it stops on Ctrl-C, the run-stop, a driver error or a stuck motion. Base moves
are short: one curve of about a meter (or turning in place and driving straight under 1 m).
Longer trips belong to Nav2.

## Problem variations: which detector for which bottle

| Variation | Detect with | Head (finding it) | Gripper (close up) | Notes |
|---|---|---|---|---|
| Any clear bottle | YOLO | weak beyond ~1 m: a 4.7 cm bottle is only ~10 px at 1.5 m on the 424×240 stream | good: the bottle is big | Fine-tuning YOLO on images of your bottle is the real fix (record bags with the localizer running) |
| Bottle with a **green sleeve** / colored band | `color:35-85` | yes, out to 2.6 m in sim | yes | Cheapest. Distance comes from width, so set `diameter`. |
| Bottle with **taped-on markers** (6 × 1.8 cm, `DICT_4X4_50`) | `aruco:10,...,15@0.018/curved=0.0239,dict=4` | ~1 m only | **yes: found in 11/12 rotations, ≤ 1.8 cm** | Printed on paper and taped around the bottle; no flat surface needed (see below). Pair it with a colored band for finding it from afar. |
| Bottle with a **marker collar** (4 flat 4 cm cards near the top) | `aruco:10@0.04/behind=..,below=..` | out to ~2 m (at 1280×720) | yes | Flat cards forming a square sleeve, so a marker always faces the camera. |
| Bottle on a **fixed spot** (a mat with a 12 cm marker beside it) | `aruco:20@0.12/0,0.12,0.135` | out to 2 m even on 424×240 | use the tag or YOLO | The "fixed spot on a table" variation: the mat says where the bottle is. |

### Taping small markers on a curved bottle (the math)

A flat marker of side `w` taped on a bottle of radius `r` (2.35 cm here) wraps an angle
`w / r` and bulges `r(1 − cos(w/2r))` out of its corners' plane. A decoder that assumes a
flat square looks for each bit cell in the wrong place; that's the error that matters (OpenCV
samples the middle ~75% of each cell, so it tolerates about 0.35 cell):

| Marker | wraps | bulge | worst cell error, head-on | viewed 30° from the side |
|---|---|---|---|---|
| 1.5 cm, 4×4 dict | 37° | 1.2 mm | 0.02 | 0.28 |
| 2.0 cm, 4×4 dict | 49° | 2.1 mm | 0.03 | 0.38 |
| 2.0 cm, 6×6 dict | 49° | 2.1 mm | 0.05 | 0.51 |
| 3.0 cm, 6×6 dict | 73° | 4.6 mm | 0.11 | 0.79 |

So: small markers, the 4×4 dictionary (fewer, bigger cells), and enough of them around
the bottle that one is always within ~30° of facing the camera. Six 1.8 cm markers with a
3 mm white margin take 6 × 2.4 cm = 14.4 cm, just inside the bottle's 14.8 cm
circumference (bigger ones overlap each other's margins, which was measurably worse).
The pose itself needs no flatness: the four corners of a taped marker still lie in one plane,
a rectangle `2r·sin(w/2r)` wide and `w` tall, so the detector solves for that shape
(`curved=` option) and the curve costs no distance accuracy. Make them: print IDs 10–15 from
`DICT_4X4_50` at 1.8 cm, cut each with a 3 mm white border, tape them in a ring around
the bottle's middle, edges vertical.

For searching from a distance, run the head camera at 1280×720
(`d435i_high_resolution.launch.py`). On the default 424×240 stream, a 4.7 cm bottle
or a 5 cm tag at 1.5 m is under 10 pixels wide.

## Run it

### MuJoCo, no ROS (fast iteration)

```bash
# one run, verbose, with a video (third person plus what each camera sees)
python3 -m water_bottle_robot.sim.pickup_sim --look clear,tag --detector aruco:10@0.05 --video out.mp4
# randomized batches: table anywhere 1-2 m away, any rotation and height, robot facing anywhere
python3 -m water_bottle_robot.sim.pickup_sim --trials 10 --look clear,sleeve --detector color:35-85
python3 -m water_bottle_robot.sim.pickup_sim --trials 10 --detector oracle   # perfect detector: the task logic alone
```

For YOLO in the sim, run it from an environment that has ultralytics. Load order matters:
the detectors are created **before** MuJoCo's renderer, because OpenVINO/ONNX crash if
they load after it (a shared-library clash; the sim handles this).

### ROS sim (the ROS nodes, TF, and the driver)

```bash
scripts/run_pickup_ros_sim.sh
```

This starts Hello Robot's MuJoCo driver with a table and a marked bottle, then
`bottle_localizer` on the sim's camera topics, then `pickup_ros`.

### Real robot, in stages

```bash
ros2 launch stretch_core stretch_driver.launch.py mode:=position broadcast_odom_tf:=True   # 1 (odom: off by default)
ros2 launch stretch_core d435i_high_resolution.launch.py                   # 2 head camera (1280x720)
ros2 launch stretch_core d405_basic.launch.py                              # 3 gripper camera
ros2 run water_bottle_robot bottle_localizer --ros-args -p bottle_file:=bottle.yaml   # 4 the team bottle
ros2 run rqt_image_view rqt_image_view /bottle/debug/head                  # 5 what it sees
ros2 topic echo /bottle/state                                              #   where it thinks it is
```

1. **Nothing moves:** hold the bottle in view of each camera and check `/bottle/state`
   against a tape measure. `cameras.*.fps` shows each detector's real speed.
2. `ros2 run water_bottle_robot pickup_ros --stop-after search`: the head looks around
   until it finds the bottle, and reports where.
3. `--stop-after place`: the base curves in beside the bottle to line up, then stops.
4. `--stop-after reach`: the arm goes to the grasp point with the gripper open, then
   pulls back without closing.
5. The full pickup: `pickup_ros --bottle bottle.yaml`.
6. Pickup, then hand it to a person: `pickup_ros --bottle bottle.yaml --handover`
   (`scripts/robot_pickup.sh handover`). After the pickup it holds the bottle out to its right
   at carrying height and lets go only when someone gives it a gentle pull. That's the handoff's
   tug detection (`handoff_controller.give_bottle`): the threshold comes from the arm effort noise
   measured while it holds still. If nobody takes it within 30 s (`--handover-timeout`), it keeps
   the bottle. `scripts/robot_pickup.sh release` opens the gripper by hand at any point.

The pickup and the handoff share the real-robot settings (gripper close target, tug detection)
in `manipulation/robot_defaults.py`.

The full checklist (making the bottle, the scene, each stage) is in [real_demo.md](real_demo.md).
The bottle's size, band, markers and which camera tracks what are all in `config/bottle.yaml`;
`ros2 run water_bottle_robot bottle_profile bottle.yaml --sheet markers.pdf` checks it and makes
the printable marker sheet.

## Sim results

(filled in from the batches)
