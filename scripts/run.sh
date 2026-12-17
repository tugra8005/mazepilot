#!/usr/bin/env bash
# One command: maze + Gazebo + model flight + live decision panel in the browser.
#   scripts/run.sh                          new random maze (seed printed)
#   SEED=123456 scripts/run.sh              that random maze again
#   scripts/run.sh worlds/generated/test_a.sdf   a fixed world (its .json must sit next to it)
#   POLICY=expert scripts/run.sh            rule-based expert instead of the model
#   NO_BROWSER=1 scripts/run.sh             do not open the panel automatically
# Ctrl-C stops the flight and closes Gazebo. Gazebo output goes to runs/gazebo.log.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PORT=8770

if pgrep -f '[g]z sim' >/dev/null; then
  echo "run.sh: Gazebo is already running; close it first (pkill -f 'gz sim')" >&2
  exit 1
fi
if (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then
  echo "run.sh: port $PORT is busy (an earlier flight still serving its panel?); stop it first" >&2
  exit 1
fi

if [[ $# -ge 1 ]]; then
  WORLD="$1"
else
  WORLD="$ROOT/worlds/generated/maze.sdf"
  .venv/bin/python -m mazepilot.world --random ${SEED:+--seed "$SEED"} --out "$WORLD"
fi
MAZE="${WORLD%.sdf}.json"
[[ -f "$MAZE" ]] || { echo "run.sh: $MAZE not found" >&2; exit 1; }

mkdir -p runs
echo "starting Gazebo (log: runs/gazebo.log) ..."
setsid scripts/sim.sh "$WORLD" >runs/gazebo.log 2>&1 &
SIM_PGID=$!

cleanup() {
  trap - EXIT INT TERM
  kill ${WATCH:-} ${OPENER:-} 2>/dev/null || true
  kill -- -"$SIM_PGID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

if [[ "${NO_BROWSER:-0}" != 1 ]]; then
  (
    until (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; do
      kill -0 "$SIM_PGID" 2>/dev/null || exit 0
      sleep 1
    done
    xdg-open "http://127.0.0.1:$PORT/" >/dev/null 2>&1
  ) &
  OPENER=$!
fi

# If Gazebo dies, stop the flight instead of leaving it waiting forever.
(
  while kill -0 "$SIM_PGID" 2>/dev/null; do sleep 1; done
  echo "run.sh: Gazebo exited; last lines of runs/gazebo.log:" >&2
  tail -n 15 runs/gazebo.log >&2
  pkill -INT -f '[m]azepilot.fly' 2>/dev/null || true
) &
WATCH=$!

# fly.sh waits until Gazebo publishes the LiDAR, then flies and serves the panel.
# Runs in the foreground so Ctrl-C reaches it.
scripts/fly.sh "$MAZE" || true
