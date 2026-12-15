#!/usr/bin/env bash
# Start Gazebo with a maze world (GUI + server).
#   scripts/sim.sh                       -> new random maze every run, written to worlds/generated/maze.sdf
#   SEED=123456 scripts/sim.sh           -> the random maze with that seed again
#   scripts/sim.sh path/to/world.sdf     -> a fixed world
#   HEADLESS=1 scripts/sim.sh            -> server only (still needs a display for the LiDAR)
# scripts/fly.sh with no argument flies worlds/generated/maze.json, i.e. the latest random maze.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -ge 1 ]]; then
  WORLD="$1"
else
  WORLD="$ROOT/worlds/generated/maze.sdf"
  (cd "$ROOT" && .venv/bin/python -m mazepilot.world --random ${SEED:+--seed "$SEED"} --out "$WORLD")
fi
# Without this, gz-transport discovery picks a non-loopback interface (wlan0,
# tailscale, docker bridges) and the GUI, server and Python never find each other.
export GZ_IP="${GZ_IP:-127.0.0.1}"
# On this machine the /tmp/.X11-unix/X<n> socket file sometimes gets replaced by a
# dead one while Xwayland still listens on the old inode and on X<n>_. Xlib accepts a
# socket path in DISPLAY, so fall back to the X<n>_ path when the normal one is dead.
if ! xdpyinfo >/dev/null 2>&1; then
  n="${DISPLAY#:}"; n="${n%%.*}"
  if [[ -S "/tmp/.X11-unix/X${n}_" ]] && DISPLAY="/tmp/.X11-unix/X${n}_" xdpyinfo >/dev/null 2>&1; then
    echo "sim.sh: DISPLAY $DISPLAY is dead, using /tmp/.X11-unix/X${n}_" >&2
    export DISPLAY="/tmp/.X11-unix/X${n}_"
  else
    echo "sim.sh: no working X display (DISPLAY=$DISPLAY); Ogre needs GLX" >&2
    exit 1
  fi
fi
# Hybrid laptop: render on the NVIDIA GPU (PRIME offload), not Mesa llvmpipe. GPU=0 to disable.
if [[ "${GPU:-1}" == 1 ]]; then
  export __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia
fi
# Ogre2 renders through GLX; force Qt onto X11 too so GUI and renderer share one display.
export QT_QPA_PLATFORM=xcb
export GZ_SIM_RESOURCE_PATH="$ROOT/models${GZ_SIM_RESOURCE_PATH:+:$GZ_SIM_RESOURCE_PATH}"
if [[ "${HEADLESS:-0}" == 1 ]]; then
  exec gz sim -s -r -v 3 "$WORLD"
fi
exec gz sim -r -v 3 "$WORLD"
