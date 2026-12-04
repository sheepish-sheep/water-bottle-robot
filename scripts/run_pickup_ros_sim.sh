#!/bin/bash
# The ROS pickup (bottle_localizer + pickup_ros) against Hello Robot's MuJoCo driver, headless.
# Exit code 0 = the task reported success. Starts the sim with a table and a marked bottle
# (sim/pickup_scene.py), the localizer on the sim's camera topics, runs pickup_ros, shuts down.
#
#   scripts/run_pickup_ros_sim.sh                  # defaults below
#   SCENE="look=clear,tag,coaster;table=1.05,-0.5,0,0.74;bottle=0.77,-0.5" scripts/run_pickup_ros_sim.sh
#   BOTTLE=bottle.yaml scripts/run_pickup_ros_sim.sh   # the team bottle (band + taped markers), everything
#                                                      # from the bottle file, as on the real robot
#
# The sim's head camera is the 424x240 stream (f ~ 300 px): a 5 cm tag is ~15 px at 1 m, too
# small to decode, so the head finds the 12 cm coaster and the gripper camera reads the tag.
source "$(dirname "$0")/_env.sh"
# rebuild first: the installed copy is NOT a link to the sources, a stale one tests old code
(cd "$WS" && colcon build --symlink-install --base-paths "$REPO" --packages-select water_bottle_robot >/dev/null) \
  || { echo "FAIL: colcon build"; exit 1; }
source "$WS/install/setup.bash"
ART=~/ros2_ws/artifacts/pickup_ros; mkdir -p "$ART"
export MUJOCO_GL=egl
export WBR_LOG_DIR=$ART
BOTTLE=${BOTTLE:-}
if [[ -n "$BOTTLE" ]]; then
  SCENE=${SCENE:-"look=clear,taped,sleeve;table=1.05,-0.5,0,0.74;bottle=0.77,-0.5"}
  LOC_ARGS=(-p bottle_file:="$BOTTLE"); TASK_ARGS=(--bottle "$BOTTLE")
fi
SCENE=${SCENE:-"look=clear,tag,coaster;table=1.05,-0.5,0,0.74;bottle=0.77,-0.5"}
HEAD_DET=${HEAD_DET:-"aruco:20@0.12/0,0.12,0.135"}
GRIP_DET=${GRIP_DET:-"aruco:10@0.05"}

kill_all() {
  for p in spawn_driver multiprocessing.spawn robot_state_publisher joint_state_publisher bottle_localizer; do
    pkill -9 -f "[${p:0:1}]${p:1}"; done
}
trap 'kill -INT $SIM $LOC 2>/dev/null; sleep 3; kill_all' EXIT

for attempt in 1 2 3; do     # the sim's startup occasionally hangs: relaunch after 120 s
  ros2 launch water_bottle_robot kitchen_sim.launch.py mode:=position use_mujoco_viewer:=false \
    use_robocasa:=false use_cameras:=true pickup_scene:="$SCENE" > "$ART/sim.log" 2>&1 &
  SIM=$!; T0=$SECONDS; UP=0
  while (( SECONDS - T0 < 120 )); do
    timeout 5 ros2 topic echo --once /gripper_camera/camera_info >/dev/null 2>&1 && { UP=1; break; }
    sleep 2
  done
  (( UP )) && break
  echo "sim not up after 120 s (attempt $attempt), relaunching"
  kill -INT $SIM 2>/dev/null; sleep 3; kill_all; sleep 2
done
(( UP )) || { echo "FAIL: sim never published camera topics"; exit 1; }
echo "sim up after $((SECONDS - T0)) s"

if [[ -n "$BOTTLE" ]]; then
  "$WBR_BIN/bottle_localizer" --ros-args -p sim:=true -p q:=0.01 "${LOC_ARGS[@]}" > "$ART/localizer.log" 2>&1 &
else
  "$WBR_BIN/bottle_localizer" --ros-args -p sim:=true -p diameter:=0.047 -p q:=0.01 \
    -p head.detector:="$HEAD_DET" -p gripper.detector:="$GRIP_DET" > "$ART/localizer.log" 2>&1 &
  TASK_ARGS=(--bottle-height 0.27)
fi
LOC=$!
sleep 5
timeout 600 "$WBR_BIN/pickup_ros" --yes "${TASK_ARGS[@]}" 2>&1 | tee "$ART/pickup_ros.log" \
  | grep -vE "move_to_pose|Waiting on|connected to"
# judge by the task's own verdict (a crash while shutting down can garble the exit code)
if grep -q "^RESULT: OK" "$ART/pickup_ros.log"; then echo "PASS"; exit 0; fi
echo "FAIL: $(grep -E '^RESULT|ABORTED' "$ART/pickup_ros.log" | tail -1)"
exit 1
