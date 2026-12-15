#!/usr/bin/env bash
# Fly the maze that scripts/sim.sh is showing, with the live decision panel.
#   scripts/fly.sh                                   brain on worlds/generated/maze.json (the latest maze from scripts/sim.sh)
#   scripts/fly.sh worlds/generated/test_a.json      another maze (must match the running world)
#   POLICY=expert scripts/fly.sh                     rule-based expert instead of the model
# Open http://127.0.0.1:8770/ next to the Gazebo window.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MAZE="${1:-$ROOT/worlds/generated/maze.json}"
export GZ_IP="${GZ_IP:-127.0.0.1}" HF_HUB_OFFLINE=1 TRANSFORMERS_VERBOSITY=error PYTHONWARNINGS=ignore

echo "waiting for Gazebo (LiDAR on /drone/scan) ..."
until gz topic -l 2>/dev/null | grep -q '^/drone/scan$' && timeout 4 gz topic -e -n 1 -t /drone/scan >/dev/null 2>&1; do
  sleep 1
done

cd "$ROOT"
exec .venv/bin/python -u -m mazepilot.fly --policy "${POLICY:-brain}" --maze "$MAZE" "${@:2}" 2>&1 \
  | grep --line-buffered -vE 'LOAD REPORT|^Key |^-{5}|UNEXPECTED|^Notes|can be ignored|Loading weights|Skipping publisher|^\s*$'
