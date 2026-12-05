#!/bin/bash
# Pass/fail test of launch/local_nav.launch.py (the navigation stage) in the MuJoCo sim, headless.
# Exit code 0 = PASS. Starts the sim with a table (no kitchen), local_nav, then local_nav_test:
# one NavigateToPose goal on the far side of the table, which the lidar only sees as four legs.
#
#   scripts/run_local_nav_sim.sh                       # defaults below
#   GOAL="2.4 0 180" TABLE=1.4,0,0.5,0.8 scripts/run_local_nav_sim.sh
#
# The sim's head depth images are mostly NaN (checked: <1% valid pixels per frame), so the table
# top is put on /bottle/obstacles by the test itself (--truth-map: what a perfect head depth
# camera would map, through the same LocalMap -> OccupancyGrid code). Everything Nav2-side is
# real: the StaticLayer on the live topic, rolling odom costmaps, Smac, RPP, the lidar layer.
# Own DDS domain (default 42) so it doesn't cross-talk with other ROS runs on the machine.
source "$(dirname "$0")/_env.sh"
(cd "$WS" && colcon build --symlink-install --base-paths "$REPO" --packages-select water_bottle_robot >/dev/null) \
  || { echo "FAIL: colcon build"; exit 1; }
source "$WS/install/setup.bash"
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID_TEST:-42}
export MUJOCO_GL=egl
ART=~/ros2_ws/artifacts/nav_staging; mkdir -p "$ART"
GOAL=${GOAL:-"2.4 0 180"}
TABLE=${TABLE:-"1.4,0,0.5,0.8"}            # odom cx,cy,sx,sy of the table top (scene: yaw 90 deg)
SCENE=${SCENE:-"look=clear;table=1.4,0,1.5708,0.74;bottle=1.3,0.1"}

# each launch in its own process group: cleanup kills the groups (no pkill -f patterns that
# could match this shell)
cleanup() {
  for g in $NAV $SIM; do kill -INT -- -"$g" 2>/dev/null; done; sleep 3
  for g in $NAV $SIM; do kill -9 -- -"$g" 2>/dev/null; done
}
trap cleanup EXIT

for attempt in 1 2 3; do     # the sim's startup occasionally hangs: relaunch after 100 s
  setsid ros2 launch water_bottle_robot kitchen_sim.launch.py mode:=navigation use_mujoco_viewer:=false \
    use_robocasa:=false use_cameras:=false pickup_scene:="$SCENE" > "$ART/sim.log" 2>&1 &
  SIM=$!; T0=$SECONDS; UP=0
  while (( SECONDS - T0 < 100 )); do
    timeout 5 ros2 topic echo --once /odom >/dev/null 2>&1 && { UP=1; break; }
    sleep 2
  done
  (( UP )) && break
  echo "sim not up after 100 s (attempt $attempt), relaunching"
  kill -9 -- -"$SIM" 2>/dev/null; SIM=; sleep 2
done
(( UP )) || { echo "FAIL: sim never published /odom"; exit 1; }
echo "sim up after $((SECONDS - T0)) s"
setsid ros2 launch water_bottle_robot local_nav.launch.py > "$ART/local_nav.log" 2>&1 &
NAV=$!
timeout 400 "$WBR_BIN/local_nav_test" --goal $GOAL --table "$TABLE" --truth-map --out "$ART/local_nav" "$@" 2>&1 \
  | grep -v Axes3D | tee "$ART/local_nav_test.log"
grep -q "^PASS" "$ART/local_nav_test.log"
