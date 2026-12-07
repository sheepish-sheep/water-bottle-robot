# Filling the bottle at the fountain (design)

How the robot fills the bottle once it has carried it to the fountain. This is the step after
**docking** (getting the bottle mouth under the spout), which
[`research_control_and_docking.md`](research_control_and_docking.md) Q2 works out in detail and
deliberately stops before — its "step 9: filling itself is out of scope". This doc is that step 9.

**Nothing here is built or tested yet.** It is a plan to implement from. No real water goes near
the robot until the sequence is proven dry and the instructor has approved it (see Safety).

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
2. **CONFIRM FLOW.** Hands-free, so water should start on its own. Confirm it actually did, don't
   assume:
   - primary: **lift effort rising** over the next ~2 s as water adds weight;
   - backup: the gripper D405 sees the stream, or the head sees the bottle, still green-banded and
     upright, not knocked.
   If no weight gain after ~4 s, the mouth is probably not in the sensor zone → back off 2 cm,
   nudge, re-present once, then abort if still nothing.
3. **WAIT / fill.** Hold position. Finish on the **first** of:
   - **weight**: lift effort reaches the empty-grip effort + the expected full-water weight (from
     `bottle.yaml` volume), i.e. the bottle is full;
   - **timeout**: a cap (e.g. 30 s) so a missed weight signal can't run forever;
   - **overflow seen**: the D405 sees water at the bottle lip.
   (A fixed timer is the crude fallback if effort proves too noisy on the real arm — measure it
   first; the pickup's effort logs show how noisy it is.)
4. **RETRACT.** Pull the bottle straight back out, the reverse of PRESENT. Leaving the sensor zone
   stops the hands-free flow by itself. Then go to the travel pose (wrist straight, arm in, lift at
   carry height), keeping the **bottle upright** the whole way so it doesn't pour.
5. **VERIFY.** Head camera: the bottle is still held and green-band upright. Lift effort: heavier
   than an empty bottle → it really got water. Log both. Then the trip's drive-back takes over.

In the trip this slots in where `go_to_fountain` currently just `--wait`s at the fountain: the wait
becomes dock → fill → retract before the drive back.

## Why the weight signal is nice

The robot already measures arm/lift effort for its grasp checks, so "is it full yet" needs **no new
sensor** — a bottle gaining ~0.5 kg of water is a large, monotonic change in lift effort, far bigger
than the ~2 % jitter the grasp check already copes with. It also doubles as the fill-*started* check
(step 2) and the did-we-get-water check (step 5). Calibrate once: log lift effort for empty vs full
at the carry pose.

## Failure modes and handling

| What goes wrong | Why | Handling |
|---|---|---|
| Water misses the mouth, spills | mouth-to-spout misalignment > bottle-mouth radius (~1.5 cm) | The D405 close-up check (research step 8) must pass before PRESENT; abort the fill if it can't reach < 5 mm in 3 tries. |
| Flow never starts | mouth outside the IR sensor zone | step 2's re-present-once-then-abort. |
| Bottle overflows | weight/overflow signal missed | the WAIT timeout caps it; auto shut-off is the backstop. |
| Bottle slips in the gripper as it fills | ~0.5 kg of water added | monitor grip; a full bottle is still within the gripper's hold, but check grip effort and abort to a safe stow if it drops. |
| Bottle tilts and pours during retract | wrist not holding upright | keep the grasp orientation locked through RETRACT; move the lift before the arm. |

## What needs building

1. **`manipulation/fill_task.py`** — a generator in the same style as `pickup_task.py`
   (`PRESENT → CONFIRM → WAIT → RETRACT → VERIFY`, each a phase, aborts on effort/vision checks),
   driven on the real robot by a thin `fill_ros` wrapper, and testable in MuJoCo with a mock
   fountain. Config in `bottle.yaml` / a new `fountain.yaml`: spout offset from the tag, present
   depth, full-water weight, timeout.
2. **The MuJoCo mock fountain** — a wall + basin + spout cylinder + the tag plane, the way
   `pickup_scene.py` adds marked bottles, plus a crude "weight rises while the mouth is under the
   spout" so the effort-based finish can be unit-tested without real water.
3. **The weight calibration** — empty vs full lift effort at the carry pose, logged on the robot.
4. **Wire it into the trip** — `fountain_trip` / `go_to_fountain` call fill between arriving and
   driving back, behind a flag (default off until proven).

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
