# Filling the bottle at the fountain (design)

How the robot fills the bottle once it has carried it to the fountain. This is the step after
**docking** (getting the bottle mouth under the spout), which
[`research_control_and_docking.md`](research_control_and_docking.md) Q2 works out in detail and
deliberately stops before — its "step 9: filling itself is out of scope". This doc is that step 9.

**Status:** implemented and unit-tested, not yet run on the robot. `manipulation/fill_task.py` is
the task logic (`test/test_fill_task.py`: a mock fountain where the bottle gains weight only when
the mouth is truly under the spout, 15 tests). `manipulation/fill_ros.py` runs it on the real robot
(`ros2 run water_bottle_robot fill_ros`), reusing the pickup's robot and step loop. No real water
has touched it. Nothing moves near real water until the sequence is proven dry and the instructor
has approved it (see **Testing on hardware** and **Safety**).

## The fountain we're filling at

An **Elkay EZH2O bottle-filling station** (the `LZ8WSSSMC` "hands-free" surface-mounted model, the
one in the catalog photo). Two features of this exact model make our job much easier:

- **Hands-free.** An infrared sensor inside the arched filling alcove starts the water on its own
  when a bottle is present in front of it, and stops when the bottle is removed. **There is no
  button or lever to press.** The robot only has to put the bottle mouth in the right place and
  wait — a big simplification, because the arm never has to actuate a control.
- **Auto shut-off.** The unit stops after its own maximum run time even if the bottle stays, so a
  stuck robot can't flood it.

The green light on the unit is the **filter status indicator**, not a fill signal — don't rely on
it to know when the bottle is full.

What this means: on a push-button or lever fountain the robot would need a second move to press the
control. On this hands-free Elkay, **presence = flow**, so the whole fill is "present, wait,
retract".

## What we already have to build on

| Thing | Where | Use for filling |
|---|---|---|
| Green band on the bottle (6 cm, near the top) | `config/bottle.yaml`, head camera | Confirms the bottle stays **upright and held** throughout the fill; the head already tracks it. |
| ArUco ring on the bottle (IDs 10–15) | `config/bottle.yaml`, gripper camera | Gives the **exact mouth position and tilt** relative to the gripper, so we aim the *mouth* under the spout, not just the gripper. |
| ArUco marker beside the fountain (proposed) | research doc Q2 | Docking precision + the stored **spout point** as an offset from the tag. |
| Lift / arm effort | `pickup_ros` grasp checks already read it | **Weigh the water.** A full bottle is heavier; rising lift effort is the fill-progress and fill-complete signal. |
| Gripper camera (D405) close-up | research doc Q2 step 8 | Final mouth-to-spout alignment to ~5 mm, and (optionally) watching the water stream start. |
| `base_path`, `follow_path`, the Kalman tracker | manipulation / perception | Reused for the docking drive; unchanged here. |

## The fill sequence

Assume docking (research doc Q2 steps 1–8) has finished: the base is parallel to the wall with the
arm side toward the fountain, and the bottle **mouth** is aligned under the spout axis to within
~5 mm–1 cm, held upright, lift set so the mouth sits ~3 cm below the spout.

1. **PRESENT.** Raise the lift / extend the arm the last few cm so the bottle mouth enters the
   alcove directly under the spout, inside the IR sensor zone. Keep the bottle upright (wrist
   holds the grasp orientation). Move slowly (≤ 3 cm/s) and stop the instant the mouth is at the
   target — no bumping the basin.
2. **CONFIRM FLOW — and that it's going IN the bottle, not past it.** Don't assume the sensor
   triggered, and don't confuse "water is flowing" with "water is landing in the bottle" — those
   are two different checks, and the second is the one that matters:
   - **Is it flowing?** The gripper D405 sees a stream (a vertical, moving bright band under the
     spout), or you hear it. This alone is *not* enough — water can flow and miss the mouth.
   - **Is it going in?** **Lift effort rising** over ~2 s. Weight only increases if water is
     actually collecting in the bottle, so a rising weight is proof it's going in, and a flat
     weight *while a stream is visible* means the water is **missing the mouth and spilling** →
     go to ADJUST, don't just wait.
   This is the whole answer to "make sure it's flowing and not going everywhere": the stream check
   says flow started, the weight check says it's landing inside.
3. **ADJUST — move the bottle around a little to catch the stream.** If flow hasn't started (no
   stream, no weight) the mouth is likely outside the IR sensor zone; if flow is visible but the
   weight is flat, the mouth is just off the stream. Either way, **jog the mouth in a small search**
   and watch for the weight to start rising:
   - a small raster/spiral, roughly ±1.5 cm, in the two **horizontal** directions that move the
     mouth *across* the vertical stream — **base translate** along the wall (left/right) and **arm**
     extension (toward/away from the wall). (Not lift: the stream is vertical, so raising or
     lowering the mouth along it doesn't change whether it's caught — lift only sets the height to
     sit under the spout.) Keep the bottle upright and don't push deeper into the basin;
   - step ~5 mm at a time, pause ~1 s, keep the step that makes the weight climb (hill-climb toward
     "going in"), and once weight is rising steadily, stop searching and hold there;
   - give up after ~4 cm of search with no weight gain → back out and abort the fill (don't keep
     water running past the bottle).
4. **WAIT / fill.** Hold the spot that's filling. Finish on the **first** of:
   - **weight**: lift effort reaches the empty-grip effort + the expected full-water weight (from
     `bottle.yaml` volume), i.e. the bottle is full — **stop before the brim** so it doesn't
     overflow as it's pulled out;
   - **weight stalls**: if the weight stops climbing while a stream is still visible, the stream has
     drifted off the mouth (or the bottle shifted) → back to ADJUST;
   - **timeout**: a cap (e.g. 30 s) so a missed signal can't run forever;
   - **overflow seen**: the D405 sees water at the bottle lip.
   (A fixed timer is the crude fallback if effort proves too noisy on the real arm — measure it
   first; the pickup's effort logs show how noisy it is.)
5. **RETRACT.** Pull the bottle straight back out, the reverse of PRESENT. Leaving the sensor zone
   stops the hands-free flow by itself. Then go to the travel pose (wrist straight, arm in, lift at
   carry height), keeping the **bottle upright** the whole way so it doesn't pour.
6. **VERIFY.** Head camera: the bottle is still held and green-band upright. Lift effort: heavier
   than an empty bottle → it really got water. Log both. Then the trip's drive-back takes over.

## Fitting the mouth under the spout (not spilling)

"Make sure it fits through the hole and doesn't go everywhere" is really three requirements, in
order:

1. **The bottle has to physically fit into the alcove.** The Elkay's filling area is a recessed
   arch; the bottle (4.7 cm wide, 27 cm tall) goes in mouth-up. Approach **straight and upright**,
   centered in the opening — a tilted or off-center insertion clips the arch edges or the splash
   guard. Check the clearance once against the real unit (alcove width/height and spout depth vs the
   bottle) and store it; if the bottle is too tall to clear the spout, lower the lift to enter, then
   raise under the spout. The docking yaw/centering (research step 8, < 5 mm) is what keeps the
   insertion square.
2. **The mouth has to be under the stream, not just the bottle in the alcove.** The opening is only
   ~2.5–3 cm across and the stream is narrow, so the *mouth* — found from the bottle's ArUco ring,
   not the gripper — must sit on the spout axis to within ~1 cm. That's the D405 close-up check
   before PRESENT and the ADJUST hill-climb during.
3. **Proof it's going in, not around.** Spillage *is* "flow with no weight gain", so the weight
   signal (step 2) is also the anti-spill check: if the bottle isn't getting heavier, water is going
   somewhere other than inside, and the robot adjusts or stops rather than running the fountain into
   the basin. Stop filling a bit **before** the brim (weight target below full) so the last bit
   doesn't slosh out on retract.

In the trip this slots in where `go_to_fountain` currently just `--wait`s at the fountain: the wait
becomes dock → fill → retract before the drive back.

## Why the weight signal is nice

The robot already measures arm/lift effort for its grasp checks, so "is it full yet" needs **no new
sensor** — a bottle gaining ~0.5 kg of water is a large, monotonic change in lift effort, far bigger
than the ~2 % jitter the grasp check already copes with. It also doubles as the fill-*started* check
(step 2) and the did-we-get-water check (step 6). Calibrate once: log lift effort for empty vs full
at the carry pose.

These three real-robot hazards are handled in code, not just noted: **noise** (median
smoothing), a **flipped effort sign** (detected and aborted with a fix-it message), and the **bottle
slipping or pouring out** (weight-collapse detection -> abort + retract). See the table and
`test/test_fill_task.py`.

## Failure modes and handling

| What goes wrong | Why | Handling |
|---|---|---|
| Water misses the mouth, spills | mouth-to-spout misalignment > bottle-mouth radius (~1.5 cm) | Caught live by a flat weight while a stream is visible (step 2) → ADJUST hill-climb; the D405 close-up check must also pass before PRESENT; abort if neither recovers it. |
| Flow never starts | mouth outside the IR sensor zone | ADJUST search (step 3) to find the sensor beam; abort after ~4 cm of search with no weight gain. |
| Bottle won't fit / clips the alcove | tilted or off-center insertion, or too tall for the spout | approach straight and upright, centered (docking < 5 mm); lower the lift to enter, then raise under the spout; store the measured clearance. |
| Bottle overflows | weight/overflow signal missed | the WAIT timeout caps it; auto shut-off is the backstop. |
| Bottle slips in the gripper / pours out as it fills | ~0.5 kg of water added | the weight collapsing from its running peak is detected (`_Clock.slipped`, threshold `slip_drop` = 0.5·full_delta) -> abort and RETRACT to a safe pose. |
| `--effort-sign` set the wrong way | a fuller bottle reads as *smaller* lift effort on some arms | detected: if the raw effort moves hard *opposite* to the sign, it aborts with "rerun with the other --effort-sign" instead of wandering the search while water runs. |
| Noisy lift effort | real arm effort jitters sample to sample | the weight is a median over the last `smooth_samples` (5) readings, so a single spike can't read as full or trigger a false fill; set `rising_delta`/`full_delta` above the measured jitter. |
| Bottle tilts and pours during retract | wrist not holding upright | keep the grasp orientation locked through RETRACT; pull the arm in (out of the alcove) first, then lower the lift. |

## What needs building

1. **`manipulation/fill_task.py`** — DONE. The generator (`PRESENT → CONFIRM → ADJUST → FILL →
   RETRACT → VERIFY`) and `FillConfig`, unit-tested in `test/test_fill_task.py` against a mock
   fountain. Config still to move into `bottle.yaml` / a new `fountain.yaml` (spout offset from the
   tag, present depth, alcove clearance, full-water weight, timeout, search extent/step).
2. **A `fill_ros` wrapper** — DONE (`manipulation/fill_ros.py`, `ros2 run water_bottle_robot
   fill_ros`; staging flags `--present-only`, `--dry-run`, `--no-base`; writes a lift-effort log).
   Still TODO (optional): `RosPickupRobot.stream_visible()` from the D405 — the task runs
   weight-only without it.
3. **A MuJoCo mock fountain for integration** — a wall + basin + spout cylinder + the tag plane, the
   way `pickup_scene.py` adds marked bottles, plus a **stream that adds weight only while the mouth
   is under the spout axis** (the unit test already models this; this is the in-sim version).
4. **The weight calibration** — empty vs full lift effort at the carry pose, logged on the robot;
   set `FillConfig.full_delta` / `effort_sign` from it.
5. **Wire it into the trip** — `fountain_trip` / `go_to_fountain` call fill between arriving and
   driving back, behind a flag (default off until proven).

## Testing on hardware (staged, run in this order)

The robot must already be **docked**: holding the bottle upright, parked parallel to the wall, mouth
roughly under the spout (`go_to_fountain` + the research-doc docking get it there). Then, from a
terminal with the driver up (`navigation.launch.py`, or the pickup's driver) and a hand on the
run-stop:

```bash
source ~/ament_ws/install/setup.bash

# 1. MOTION ONLY, no water: present the mouth under the spout and back out. Watch the mouth land.
ros2 run water_bottle_robot fill_ros --present-only --no-base          # holds ~3 s at the spout
ros2 run water_bottle_robot fill_ros --dry-run --no-base               # present then straight back

# 2. Tune the present geometry from what you saw (mouth too low / not deep enough):
ros2 run water_bottle_robot fill_ros --present-only --rise 0.04 --present-depth 0.06 --no-base

# 3. CALIBRATE the weight. With the bottle held at the carry pose, read lift_effort empty, then
#    pour ~0.5 L in by hand and read it full. The log fill_ros writes (path printed at the end,
#    ~/.ros/... .csv, column lift_effort) has the numbers. full_delta = |full - empty|;
#    effort_sign = +1 if full reads LARGER, -1 if smaller.

# 4. REAL water, instructor OK, towel down, finger on the run-stop. Fill a LITTLE first:
ros2 run water_bottle_robot fill_ros --no-base --full-delta <measured> --effort-sign <+1/-1> \
     --stop-fraction 0.4 --timeout 20
#    Then raise --stop-fraction toward 0.9 once it reliably stops on weight, and drop --no-base
#    to allow the along-wall search if the mouth needs side-to-side adjustment.
```

Every stage prints each phase as it happens and logs lift_effort per tick, so you can plot the
weight curve and see exactly where CONFIRM/ADJUST/FILL triggered. `--yes` skips the prompt once a
mode is trusted. Ctrl-C stops the base and arm at any point.

## Safety — real water last

Water and a robot full of motors and a computer don't mix. Follow the research doc's staging, and in
this order:

1. **Dry, no water, paper target.** Tape a cross-hair under the spout; run PRESENT and the D405
   check; measure the mouth-to-target offset ×10. No flow.
2. **Mock fountain in the lab** — cardboard with the same tag and a dowel "spout" — before the real
   corridor unit.
3. **Catch tray + empty bottle** at the real fountain, still no intent to fill, to watch the present
   and retract near the real basin.
4. **Real water only after the instructor approves**, with the weight-based finish and the timeout
   both in, a person on the run-stop, and a towel down. Fill a little first, not a full bottle.

Until step 4, the demo's fountain stop stays a **pause** (`go_to_fountain --wait`), which is what the
current milestone shows anyway.
