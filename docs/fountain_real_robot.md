# Driving to the WVH water fountain on the real Stretch

Record where the fountain is once, then send the robot there from anywhere on WVH's first
floor. Do this through **Moonlight** (the robot's desktop), not plain SSH. You need RViz for
steps 4, 6 and 8.

Every step that moves the robot is marked **MOVES**. For those, keep a hand on the run-stop
button and have someone walk next to the robot. Ctrl+C in the terminal also stops it.

## 0. Before you start

- The robot is charged and **unplugged from the charger**.
- Laptop and robot are on the same network: campus Wi-Fi, or the robot's hotspot if campus Wi-Fi blocks them.
- Connect with Moonlight. The first time, pair it: on the laptop run
  `ssh -L 47990:localhost:47990 user@ROBOT_IP`, open https://localhost:47990 in the browser
  (accept the certificate warning), go to **PIN** and enter the code Moonlight shows.
  Then click the robot, then **Desktop**.

## 1. Get the code (once; doesn't move the robot)

The robot's copy of the repo is in `~/ament_ws/src/water-bottle-robot`. If it isn't, find it with
`ls ~/ament_ws/src`.

```bash
cd ~/ament_ws/src/water-bottle-robot
git status                      # "nothing to commit"? Then go on. Changed files? Ask whoever made them first.
git fetch && git checkout fountain-fixes && git pull
cd ~/ament_ws && colcon build --packages-select water_bottle_robot
```

`fountain-fixes` is the `bottle-pickup` branch plus the fountain fixes, so the pickup code is
still there.

## 2. Start everything (terminal 1; doesn't move the robot)

```bash
source ~/ament_ws/install/setup.bash
ros2 launch parcs_stretch_nav2 navigation.launch.py teleop_type:=keyboard
```

RViz opens. If there's a **Startup** button at the bottom left, press it. Leave this terminal running.

## 3. Check the robot (terminal 2; doesn't move the robot)

Open a new terminal, and run this in **every new terminal**:
`source ~/ament_ws/install/setup.bash`

```bash
ros2 topic echo --once /is_homed        # data: true ?
ros2 topic hz /scan_filtered            # a steady rate (around 10 Hz)? Ctrl+C to stop
```

**MOVES (arm and lift):** if `/is_homed` says `false`, clear the space around the robot and run
`ros2 service call /home_the_robot std_srvs/srv/Trigger`. It takes about 30 s.
Without homing, the script can't stow the arm.

## 4. Tell the robot where it is (RViz; doesn't move the robot)

In RViz, click **2D Pose Estimate**. Click where the robot really is on the map and drag in the
direction it's facing. The red laser dots should land on the black map walls. If they're off,
do it again.

Until you do this, AMCL thinks the robot is at its built-in start, (19, 19) on the map, at the
T-junction of the upper hallway.

## 5. Drive to the fountain by hand (terminal 2; MOVES)

```bash
ros2 service call /switch_to_navigation_mode std_srvs/srv/Trigger
ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -r cmd_vel:=/stretch/cmd_vel
```

Press `z` a few times first, to slow down. Drive slowly: AMCL keeps track as you go. Watch that
the red dots stay on the walls.

**Where to park:** about 0.6–0.8 m from the fountain, **facing it**, in the open part of the
floor. The fountain is in a small corner, so **don't drive into the corner**. Park at its
mouth. The obstacle avoidance won't drive forward with anything closer than 45 cm in front, and
it steers away from side walls closer than 30–45 cm, so it may not be able to get deep into the
corner by itself.

Then press **Ctrl+C** to stop teleop. Never run teleop and `go_to_fountain` at the same time.

## 6. Record the spot (terminal 2; doesn't move the robot)

```bash
ros2 run water_bottle_robot go_to_fountain --add-here fountain
```

What it can say:

- `OK: Nav2 can plan to this spot` and `saved ...`: done.
- `PROBLEM: this spot ... is inside a keep-out zone, a wall, or too close to one`: the class map
  has pink "keep-out" zones along some walls, and Nav2 never plans into them. It offers the
  nearest spot it *can* reach from the hallways (within 3 m, without crossing a wall), and the
  robot will stop there and turn to face the fountain. Type `y` to save that spot, or `n`, drive the
  robot a bit toward the open hallway, and record again.
- `PROBLEM: ... is in a pocket cut off from the hallways`: the robot's pose is on grey (never
  scanned) floor outside the hallways. Usually the pose is wrong: set 2D Pose Estimate and record again.
- `There's no reachable spot within 3 m`: drive the robot out into the open hallway and record again.
- `WARNING: couldn't find the map's image file`: the check still runs, but it can't tell white
  (scanned) floor from grey. Make sure in RViz that the robot is on white floor.
- `WARNING: AMCL isn't sure where the robot is`: drive back and forth a little until the red dots
  sit on the walls, then record again.

It's saved in `~/.ros/water_bottle_robot/fountains.yaml` on the robot. Recording again with
the same name replaces the old spot.

A copy of the WVH spot is kept in the repo in `config/fountains.yaml`. To use it without
recording, run `cp ~/ament_ws/src/water-bottle-robot/config/fountains.yaml ~/.ros/water_bottle_robot/`
(make the folder first with `mkdir -p ~/.ros/water_bottle_robot` if needed).

## 7. Move the robot away (MOVES)

Drive it with teleop (step 5's command) to where you want to start, then press Ctrl+C. For the
first try, go **2–3 m away in a straight line**. Go farther once that works.

**Where it can start:** anywhere in the white hallway area of the map, ideally 0.5 m or more from
walls, so it can turn. Not inside a pink zone, and not in a doorway or a room that isn't on the map.

## 8. Go (terminal 2; MOVES)

1. In RViz, set **2D Pose Estimate** again, even if you just drove there. It's quick insurance.
2. Run:

   ```bash
   ros2 run water_bottle_robot go_to_fountain --localize manual
   ```

3. It stows the arm (**the arm and lift move**), prints where AMCL thinks the robot is, and asks
   `Drive now? [y/N]`. Check RViz, then type `y`.

It plans with Nav2 and drives at up to 0.2 m/s with our obstacle avoidance. At the end it
turns to face the fountain and prints `arrived at 'fountain'`.

## If something goes wrong

| What you see | What to do |
|---|---|
| `waiting for planner_server to be active` | Press **Startup** in RViz, or restart terminal 1. |
| `No lidar scans on /scan_filtered` | Check `ros2 topic hz /scan_filtered`. If only `/scan` works, add `--scan-topic /scan`. |
| `Nav2 found no path to any fountain` | The robot's pose in RViz is wrong (set 2D Pose Estimate again), it's standing in a pink zone or right against a wall (drive it into the open hallway), or something is blocking the way (a person, a cart, a closed door). |
| Sits at `Getting path...` for more than 30 s | Nav2 didn't start properly. Ctrl+C, restart terminal 1, press Startup if shown, set 2D Pose Estimate, run again. |
| `that's AMCL's built-in starting guess` | You didn't set 2D Pose Estimate. Answer `n`, set it, run again. |
| `stuck (...), backing up and replanning` | Normal when something's in the way. After 3 of these it backs up and hands over to Nav2's own controller (`handing the rest of the drive to Nav2`). |
| Drives the wrong way or into a wall | Ctrl+C or run-stop. Almost always the pose was wrong: set 2D Pose Estimate and check the red dots. |
| Gets close but never says `arrived` | It can't fit into the spot. Record the spot farther from the corner (steps 5–6). |
| Our avoidance struggles all the way | Let Nav2 drive the whole way: `ros2 run water_bottle_robot go_to_fountain --localize manual --controller nav2` |
| `paused: no map -> base_link pose` | AMCL or the class launch died. Look at terminal 1. |
| Lots of nodes from other robots in `ros2 node list` | Another robot on the same network. In every terminal, run `export ROS_DOMAIN_ID=<a number 1-100 nobody else uses>`, then restart terminal 1. |

Useful options: `--max-v 0.15` to drive slower, `--timeout 900` for more time (default:
2 min + 3x the planned route at full speed), `--handover-after 0` to never hand over to Nav2,
`--yes` to skip the questions.
