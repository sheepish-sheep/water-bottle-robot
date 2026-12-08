# Finding and picking up a water bottle (both cameras)

The robot looks all the way round with its head camera, fixes the bottle's spot, parks
beside the table with the bottle on the arm's line, then reaches closed-loop. The gripper
camera refines the spot as it gets close. It grasps, checks that it really has the
bottle, and lifts it.

Two halves, each swappable:

```
 head camera (D435i) ─┐                                         ┌─ scan + fix (head only, 360 deg)
                      ├─ bottle_localizer ── /bottle/state ── pickup task ─┼─ park (one curve beside the table, lidar-checked)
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

## Problem 2: the logic was hard-coded, then too general

The fixed-spot handoff only reached to a spot you measured. The next version (up to
2026-12-05) searched like a person, turned the base, mapped around the bottle, planned
routes round tables and called Nav2. On robot 3061 on 2026-12-05 it succeeded 2 times in 15:
seven runs ended in the search (turns judged blocked by specks on the map, real sightings
rejected by the confirm step), five while placing the base (map blocked, bottle lost while
driving), one ran out of attempts re-planning without ever grasping.

**Since 2026-12-08 it assumes the demo's setup** and fails with a message naming the
assumption when it doesn't hold:

- there is **one** bottle (ours), and it **doesn't move** by itself;
- it stands on a **table 0.55–0.85 m high**, at most **20 cm in from the edge** nearest the
  robot, within **2.8 m** of the robot in **any direction**, with clear floor along that edge;
- (`--scenario handoff`: a person holds it out near the robot and keeps it still).

The stages (`manipulation/pickup_task.py`):

1. **SCAN** (while the arm and lift fold into the travel pose: the scan only needs the head): the head alone sweeps **all the way round**: 11 still looks 0.57 rad apart from
   pan +1.70 to −4.00 (its limits), at tilt −0.45, 0.8 s each, with slow moves between them (the
   camera blurs above ~0.2 rad/s). The pan range (330°) plus the camera's ~42° view covers the
   whole circle, so **the base never turns to search**. Every head measurement at a plausible
   height (the table band; not on the floor, not on the robot or its own empty gripper, not too
   high or too far) from **either camera** goes into one pile in odom (in the travel pose the
   gripper camera looks out to the arm's side and sees a bottle there that the stowed gripper
   hides from the head) (heights get 5 cm of slack for depth noise). **Nothing is rejected on
   one look (debouncing):** a look goes on while new hits keep coming (up to 2.5 s); a spot seen
   on most frames of one look (6 in 0.8 s) ends the sweep at once. After the sweep, a spot with
   6+ views and no other spot even half as strong is taken straight away (robot 3061, 2026-12-08:
   the extra looks only cost time). **Marker confirmation:** the head's image is also read for
   the bottle's ArUco markers (`head_markers` in the localizer, on when the bottle file has a
   band for the head and markers). A spot within 1.2 m (where 1.8 cm markers are ~17 px or more)
   must show its markers before it's taken, after a 2 s centred look if none came yet; a green
   thing without them (robot 3061's own gripper, 2026-12-08) loses to one with them. A close spot
   whose markers never show isn't dropped: it's taken only if nothing better turns up
   (`FOUND ... NO markers`). Farther spots go ahead and the gripper camera reads the markers up
   close. Otherwise every candidate spot (the best 3) gets a still look centred on it (3 s, up to 5 s while hits
   keep coming), and the candidates are **compared, not judged alone**: the one seen on the most
   frames per second wins, if it has at least 3. So a far bottle the detector only catches now
   and then still wins when there's nothing better, and something that flickers on 1 frame in 25
   loses to it. With nothing at all: one slower sweep (1.8 s looks), the same checks, then it
   gives up (~75 s in all).
2. **FIX:** 1 s looking straight at it; the median of the head's measurements there is **the
   spot** (`ctx.lock`, odom) from here on. The head aims at it through every turn and drive.
   Losing sight of it (driving, the stowed gripper between the head and the bottle at the
   table) is expected and harmless: nothing ever searches again. Fresh looks refine it; the
   gripper camera's view, when it has one, overrides the head's.
   **The table's edge:** while it looks, the head's depth maps the table top
   (`perception/occupancy.py`, `/bottle/obstacles`). `table_edge` marches across that map from
   the robot's side toward the bottle in parallel lines and fits a line (RANSAC) through the
   first table cell of each: the edge's direction and how far in the bottle stands. A chair or
   bag in front only adds outliers. No clear edge: it takes the edge to face the robot.
3. **PARK:** one pose: **alongside the edge**, the bottle on the arm's line at arm 0.30 m
   (0.34, 0.26, 0.38 if that one isn't clear), every base corner at least 6 cm out of the
   table. If the bottle is already on the arm's line within reach, it only turns. **How it
   gets there (`manipulation/base_path.py`):** one smooth curve, a cubic spline that leaves along
   the base's heading (or after turning in place) and arrives along the edge, driving forward
   or in reverse, at up to 0.30 m/s and 1.0 rad/s. Candidates are tried fastest first (estimated
   drive time: a long turn in place costs what it takes) and each must be clear of the **live base
   lidar** (`/scan_filtered`): the footprint + 5 cm checked every 3 cm along the curve and
   through the turns in place at either end. If the direct curves are blocked (a chair on the
   way), curves that leave 20–60° off and bow around it. Nothing clear: it stops and says what
   it tried. The curve is followed closed-loop on odom (pure pursuit, then a creep and a turn
   to within ~1 cm and 2°) with base velocities (the driver's navigation mode and
   `/stretch/cmd_vel`, back to position mode after every curve and on any stop; it stops if
   odom goes stale or the base gets 15 cm off the curve). Robots without velocity control turn,
   drive straight and turn. Then a small turn to put the spot exactly on the arm's line, and a
   1 s look to refine it.
   **Travel pose:** wrist straight out along the arm, arm in, lift high: the fingertips (or
   the held bottle's bottom) at 0.85 m, above the table top, so the gripper may be over the
   table while the base stays beside it. The wrist never folds in, so it never swings near the
   lift's rail.
3. **Closed-loop reach, one smooth motion:** the reach acts on the gripper camera's own
   measurements when it has them, else on the estimate taken before the arm moved: up close the
   gripper hides part of the bottle from the head, and the head's estimate slid 11 cm on the
   robot. Without a gripper-camera view yet, the arm first goes out to 15 cm short of the grasp
   for one (`GRIPPER_LOOK`; for a short reach it looks from where the arm is). Then the base fixes the side error and the lift goes to the grasp
   height, and the arm extends **in one continuous move** to 8 cm short of the bottle; every
   0.25 s the target is updated, and the motion profile simply carries on toward the new target
   (no stopping).
   At the pre-grasp the gripper camera dominates the fusion (its uncertainty is much
   smaller). It waits 2 s for it there, 2 s more if the camera is sending images (a slow
   detector). If it still hasn't seen the bottle it grasps at the head's fixed spot and logs why
   (`FINAL_BLIND`: the camera sent no images, stalled, or sent images without the bottle);
   the grasp check catches a miss. A correction happens there only if the bottle is over 1.5 cm off, then one slow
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
5. **Retry:** a missed grasp backs off and tries again from the same spot (3 grasps at most). If
   the reach finds the bottle more than 6 cm off the arm's line, it pulls the arm in and parks again from the refined spot (4 parks at most). Neither goes back
   to SCAN: the bottle hasn't moved.

Safety on the robot: it asks before moving; it refuses if not homed or the run-stop is
pressed; it warns when a camera sends no images; it stops on Ctrl-C, the run-stop, a driver error or a stuck motion. Base moves
are short: one curve of a meter or two, checked on the lidar. Longer trips belong to Nav2.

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
# randomized batches: table 1-1.8 m away in any direction, 0.6-0.8 m high, turned +-17 deg,
# bottle 5-18 cm in from its near edge, robot facing anywhere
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
2. `ros2 run water_bottle_robot pickup_ros --stop-after search`: the head looks all the way
   round (the base doesn't move), fixes the spot and the table's edge, and reports them.
3. `--stop-after place`: the base curves in beside the table to line up, then stops.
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
