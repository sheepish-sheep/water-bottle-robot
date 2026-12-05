# Bottle handoff on the real Stretch (fixed-spot version)

The same handoff as the simulation (raise, unfold, reach, grasp, wait for the
person to let go, hold, hand back on a tug, pull the arm in), but **without the camera**:
the person holds the bottle at a spot you measure and mark beforehand, and you
tell the robot where it is.

- `handoff_real` (or `handoff_ros`, below): the only programs here that **move the robot**. It asks
  before moving (type `go`), runs at half the sim speed, stops on Ctrl-C, on
  the run-stop button, or if any motion doesn't finish in time.
- `handoff_real_check`: read-only. It never moves the robot.

Both run **on the robot's own computer** and use Hello Robot's `stretch_body`
library, which is already installed there. Nothing here uses ROS.

> This code has only been tested against the MuJoCo simulation and a fake
> robot (`test/test_handoff_real.py`), never on hardware. Go through the
> stages in order and don't skip the dry runs.

## What you need

- The robot, charged, in a clear area: about 1.5 m free on its **right** side
  (the arm reaches out to the right).
- Tape measure, floor tape.
- A dry, ordinary water bottle, 6.4-8 cm across. Start with an empty one.
- For the first tests: something to hold the bottle still at a fixed height,
  e.g. a bottle-sized cup or clamp on a stool or a stack of boxes.
- Two people: one at the laptop, one with a hand on the **run-stop** (the lit
  button on top of the robot's head).

## 0. Get the code onto the robot (once)

It's a ROS 2 package (`water_bottle_robot`), built in the robot's `~/ament_ws`:

```bash
ssh <user>@<robot>
cd ~/ament_ws/src
git clone https://github.com/sheepish-sheep/water-bottle-robot.git
cd water-bottle-robot && git checkout ros2-package
cd ~/ament_ws && colcon build --packages-select water_bottle_robot
```

Every terminal: `source ~/ament_ws/install/setup.bash` (the robot's `.bashrc`
usually does this already).

Updating: `cd ~/ament_ws/src/water-bottle-robot && git pull`, then the
`colcon build` line again (without `--symlink-install`, a pull alone doesn't
change the installed copy).

## 1. Every power-up

```bash
stretch_free_robot_process.py      # make sure nothing else (stretch_driver/ROS) is using the robot
stretch_robot_home.py              # homing: MOVES the lift, arm and gripper to find their limits
ros2 run water_bottle_robot handoff_real_check status   # read-only
```

`status` should say `homed: True`, `run-stop: released`, a battery above
about 11.5 V, and list `wrist_yaw ... stretch_gripper` under end of arm.

## 2. Mark the spot

- **Distance:** measure sideways, straight out to the robot's **right**, from
  the middle of the base (halfway between the two drive wheels) to where the
  center of the bottle will be. Use **0.70 m** to start (works for 0.53-0.84).
  Put a tape cross on the floor there.
- **Hand height:** height above the floor of the **top of the hand** (or the
  top of the stand) holding the bottle. Use **0.83 m** to start. The robot
  grasps 7 cm above it, so at least 15 cm of bottle must stick out above the
  hand.

## 3. Dry run: line up the spot (no bottle needed)

```bash
ros2 run water_bottle_robot handoff_real --distance 0.70 --hand-top 0.83 --dry-run
```

The robot raises, unfolds the gripper, opens it, reaches slowly to the grasp
point, holds 4 s, then pulls the arm back in. Nothing is grasped.

While it holds: the spot between the open fingers, about **5 cm in from the
fingertips**, is where the bottle's center should be. Compare with your tape
cross:

| Gripper ends up... | Fix |
|---|---|
| short of / past the cross (sideways) | change `--distance` by that much |
| too high / too low | change `--hand-top` by that much |
| in front of / behind the cross | move the cross (the bottle must be on the arm's line) |

Repeat until it lines up within about 1 cm. Then do it once more with the
bottle in its stand at the cross: the open fingers should end up around the
bottle without touching it.

## 4. The tug (nothing to measure)

The robot hands the bottle back only when the person pulls on it. The
threshold is set automatically on every hand-back:

1. The arm stops and settles.
2. It measures how much the arm effort jitters for about 1.5 s while nobody
   pulls.
3. It lets go when the effort, averaged over 0.5 s, drops by more than 5x that
   jitter.

The terminal prints `TUG_ARMED ... threshold X` when it's ready.

Measured on our robot: the still effort jitters by about 2 pct, and a gentle
but firm pull changes it by about 9. Pulls much weaker than that (about 6 or
less) are often missed. `--tug-threshold` is only a minimum (default 3). If
pulling makes the effort go *up* on your robot, use `--tug-sign -1`.

To check a run afterwards (no robot connection needed):

```bash
ros2 run water_bottle_robot handoff_real_check tug-log ~/ament_ws/artifacts/handoff_real/run_<time>.csv
```

It prints the threshold the robot would pick, whether your pull would have
released the bottle, and the `--tug-sign` to use.

## 5. Handoff from the stand, then from a person

```bash
ros2 run water_bottle_robot handoff_real --distance D --hand-top H
```

with D and H from step 3.

When the robot offers the bottle back, the person **takes hold of it as soon
as the arm stops and keeps holding it**. That way the bottle is already in
their hand if the robot ever lets go early. Once `TUG_ARMED` appears, they
pull toward themselves, gently but firmly, for about half a second.

1. **Bottle in the stand.** When the fingers close, the robot waits 1.8 s
   for the person to let go, then pulls the arm in sideways. It doesn't lift
   first, so in those 1.8 s **lower the stand away** from under the bottle.
   That's the stand "letting go"; otherwise the arm drags the stand along.
   The robot holds the bottle, then reaches back out. When it's offered back,
   hold the bottle and pull gently: it opens and backs away.
2. **Empty bottle, held by a person** standing on the cross, holding the
   bottle near the bottom with the top of their hand at H, and **holding
   still** until the fingers close. Let go once the gripper has closed.
3. **Full bottle**, the same way.

If nobody pulls within 10 s, it keeps the bottle, retracts, and asks you to take
it before opening the gripper. It never just drops it.

At the end it leaves the arm pulled in with the gripper still pointing out; it
doesn't fold the gripper back or lower the lift. Add `--stow` if you want that
(it closes the gripper first and won't fold if anything is still in it).

## Same thing through ROS (`handoff_ros`)

`handoff_ros` does exactly the same handoff with the same options, but sends its
commands through Hello Robot's ROS driver (`stretch_driver`) instead of
`stretch_body`. Use it once the `stretch_body` version works, as the step toward
running the handoff together with navigation. Don't run `stretch_free_robot_process.py`
for this one: the driver has to be running.

```bash
ros2 launch stretch_core stretch_driver.launch.py mode:=position     # terminal 1
ros2 run water_bottle_robot handoff_ros --distance D --hand-top H --dry-run     # terminal 2
```

It has been run against Hello Robot's MuJoCo driver
(`scripts/run_handoff_ros_sim.sh`, dry run only), never on hardware. Redo
the dry run with it before a real handoff: the gripper goes through the driver's
own units and speed. "Open" asks the driver for wider than the gripper can go,
and the driver clips that to the robot's limit (on our robot about 290-330 pct;
the textbook "50 pct = open" only opens it part way). Check that the gripper
opens fully and that the printed gripper readings match the `stretch_body` runs.

## With the gripper camera (`handoff_ros --camera`)

The camera lines the robot up with the bottle before it grasps, so the spot
only has to be within a few cm. Setup and steps: [gripper_camera.md](gripper_camera.md).

## Tuning

| Problem | Try |
|---|---|
| it closes on nothing and carries on | there's no "holding" check by default (on our robot the bendy fingers read about the same with or without a bottle), so watch for this: redo the dry run |
| bottle slips in the fingers | squeeze harder: `--close-pct -40` (default -20, shared with the pickup in `robot_defaults.py`; -100 is the maximum) |
| bottle dents | squeeze less: `--close-pct -10` |
| doesn't let go when pulled | pull a bit harder and for at least 1/2 s; check with `tug-log` |
| lets go before anyone pulls | raise the minimum: `--tug-threshold 8` |
| "motion didn't finish" | something blocked a joint: check for contact, then run again |
| everything feels slow | `--speed 0.8` (only after it works at 0.5) |

Every run writes a log of phases, joint positions, gripper and arm effort to
`~/ament_ws/artifacts/handoff_real/run_<time>.csv`. Send it over when something
goes wrong.

## For the video

Film from the robot's right-front, so the bottle, the gripper and the person's
hand are all visible. A full handoff takes about 1-1.5 minutes at `--speed 0.5`.
