#!/bin/bash
# The bottle pickup on the REAL Stretch, one stage at a time. Run ON THE ROBOT, after
#   ros2 launch water_bottle_robot pickup_robot.launch.py        (driver, cameras, localizer)
#
#   scripts/robot_pickup.sh check     # read-only: is everything up? where's the bottle? (nothing moves)
#   scripts/robot_pickup.sh search    # MOVES: travel pose, head scan (and base turns) until it finds it
#   scripts/robot_pickup.sh place     # MOVES: + drives the base next to the bottle, then stops
#   scripts/robot_pickup.sh reach     # MOVES: + reaches with the gripper open, pulls back, no grasp
#   scripts/robot_pickup.sh full      # MOVES: the whole pickup
#   scripts/robot_pickup.sh handover  # MOVES: the whole pickup, then holds the bottle out to its right
#                                     # and lets go when someone gives it a gentle pull
#   scripts/robot_pickup.sh release   # MOVES: opens the gripper (hold the bottle), then stows the arm
#                                     # (also: --release; the localizer needn't be running)
# Env: BOTTLE (default: the bottle_file the running bottle_localizer was started with; if you
# set it and it differs, the script refuses), SPEED=1.0 (fraction of the default speeds; the final approach to the bottle is always slow),
# CLOSE_PCT (gripper close target, default pickup_ros's -20; lower squeezes harder, 0 = fingertips touch). Extra arguments go to pickup_ros. Every moving stage asks you to type 'go'.
# Logs: ~/ament_ws/artifacts/pickup_real/ (run_*.csv from pickup_ros, stage_*.log from here).
set -o pipefail
STAGE=${1:-check}; shift || true
SPEED=${SPEED:-1.0}
GRIP=(); [[ -n "$CLOSE_PCT" ]] && GRIP=(--close-pct "$CLOSE_PCT")
source /opt/ros/humble/setup.bash
source ~/ament_ws/install/setup.bash
# the workspace this script lives in (<ws>/src/water-bottle-robot/scripts/), overlaid on ament_ws:
# with the pickup in its own worktree (e.g. ~/pickup_ws) and another branch in ament_ws, this runs
# THIS copy of the package, not whichever was sourced last
WS=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
if [[ -f "$WS/install/setup.bash" && "$WS" != "$(cd ~/ament_ws && pwd)" ]]; then
  source "$WS/install/setup.bash"
fi
echo "package: $(ros2 pkg prefix water_bottle_robot)"
# the task must use the SAME bottle file as the localizer (heights, size): take the localizer's
LOC_BOTTLE=$(timeout 8 ros2 param get /bottle_localizer bottle_file 2>/dev/null | sed -n 's/^String value is: //p')
if [[ -z "$BOTTLE" ]]; then
  BOTTLE=${LOC_BOTTLE:-bottle.yaml}
elif [[ -n "$LOC_BOTTLE" && "$LOC_BOTTLE" != "$BOTTLE" ]]; then
  echo "BOTTLE=$BOTTLE but the running localizer uses bottle_file '$LOC_BOTTLE'. Use the same one"
  echo "(unset BOTTLE to take the localizer's)."
  exit 2
fi
echo "bottle file: $BOTTLE"
export WBR_LOG_DIR=${WBR_LOG_DIR:-~/ament_ws/artifacts/pickup_real}
mkdir -p "$WBR_LOG_DIR"
LOG="$WBR_LOG_DIR/stage_$(date +%Y%m%d_%H%M%S)_$STAGE.log"

check() {
  local ok=1
  echo "== bottle file"; ros2 run water_bottle_robot bottle_profile "$BOTTLE" || ok=0
  echo "== topics (rate over 3 s)"
  for t in /stretch/joint_states /camera/color/image_raw /gripper_camera/color/image_rect_raw /bottle/state; do
    r=$(timeout 4 ros2 topic hz "$t" 2>/dev/null | grep -m1 "average rate" | awk '{print $3}')
    if [[ -n "$r" ]]; then printf "  %-42s %6s Hz\n" "$t" "$r"; else printf "  %-42s MISSING\n" "$t"; ok=0; fi
  done
  echo "== odom (needs broadcast_odom_tf:=True)"
  # collect, then search: piping into grep -q kills tf2_echo early (SIGPIPE), and with pipefail
  # that made the check fail with odom right there. tf2_echo takes 2-5 s to start on the robot.
  local tf; tf=$(timeout 8 ros2 run tf2_ros tf2_echo odom base_link 2>/dev/null)
  if grep -q Translation <<<"$tf"; then echo "  ok"
  else echo "  MISSING: start the driver with broadcast_odom_tf:=True (pickup_robot.launch.py does)"; ok=0; fi
  echo "== homed / run-stop"
  echo "  homed:      $(timeout 4 ros2 topic echo --once /is_homed 2>/dev/null | grep data | awk '{print $2}')"
  echo "  runstopped: $(timeout 4 ros2 topic echo --once /is_runstopped 2>/dev/null | grep data | awk '{print $2}')"
  echo "== where the localizer thinks the bottle is"
  timeout 4 ros2 topic echo --once --full-length /bottle/state 2>/dev/null | sed -n 's/^data: //p' \
    | python3 -c "
import json, sys, ast
raw = sys.stdin.read().strip()
if not raw: print('  no /bottle/state'); sys.exit()
s = json.loads(ast.literal_eval(raw) if raw[0] in '\'\"' else raw)
print('  frame    ', s.get('frame'), '| seen:', s.get('seen'), '' if s.get('seen') else '(fine if no bottle is in view; not part of the check)')
if s.get('seen'):
    print('  position ', [round(v, 3) for v in s['position']], 'm (odom)')
    print('  sigma    ', [round(s['cov'][i][i] ** 0.5 * 100, 1) for i in range(3)], 'cm')
    print('  age      ', s.get('age'), 's   last seen by:', s.get('sources'))
for cam, c in (s.get('cameras') or {}).items():
    print(f'  {cam:9s}', c)
"
  (( ok )) && echo "CHECK OK" || { echo "CHECK FAILED (see above)"; return 1; }
}

case "$STAGE" in
  check) check 2>&1 | tee "$LOG" ;;
  search|place|reach)
    ros2 run water_bottle_robot pickup_ros --bottle "$BOTTLE" --speed "$SPEED" "${GRIP[@]}" --stop-after "$STAGE" "$@" 2>&1 | tee "$LOG" ;;
  full)
    ros2 run water_bottle_robot pickup_ros --bottle "$BOTTLE" --speed "$SPEED" "${GRIP[@]}" "$@" 2>&1 | tee "$LOG" ;;
  handover)
    ros2 run water_bottle_robot pickup_ros --bottle "$BOTTLE" --speed "$SPEED" "${GRIP[@]}" --handover "$@" 2>&1 | tee "$LOG" ;;
  release|--release)
    ros2 run water_bottle_robot pickup_ros --bottle "$BOTTLE" --speed "$SPEED" "${GRIP[@]}" --release "$@" 2>&1 | tee "$LOG" ;;
  *) sed -n 2,18p "$0"; exit 2 ;;
esac
