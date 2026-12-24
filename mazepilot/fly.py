"""Fly one maze in Gazebo: puts the drone, the policy and the observers together and runs the flight.

  GZ_IP=127.0.0.1 python -m mazepilot.fly --policy expert
  GZ_IP=127.0.0.1 python -m mazepilot.fly --policy brain              # fine-tuned TinyStories-8M
  GZ_IP=127.0.0.1 python -m mazepilot.fly --policy brain --no-mask    # model may pick walls; safety layer refuses

Each decision is logged to runs/<timestamp>-<policy>.jsonl.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from .control import DroneLink
from .flight import Flight, FlightObserver
from .observers import ConsoleObserver, JsonlLog, PanelObserver
from .panel import Panel
from .paths import DEFAULT_CKPT, DEFAULT_WORLD, RUNS
from .policies import POLICIES
from .world import load_maze


def _keep_serving(panel: Panel) -> None:
    print(f"panel stays up at {panel.url} - Ctrl-C to quit", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="expert", choices=list(POLICIES))
    ap.add_argument("--maze", type=Path, default=DEFAULT_WORLD.with_suffix(".json"))
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--no-mask", action="store_true", help="do not hide walled directions from the model")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--panel-port", type=int, default=8770, help="live decision page; 0 = off")
    ap.add_argument("--exit", action="store_true", help="quit right after landing (default: keep the panel up)")
    a = ap.parse_args()

    maze, cell_size = load_maze(a.maze)
    entry = POLICIES[a.policy]
    policy = entry.build(a.ckpt, not a.no_mask)
    drone = DroneLink(cell_size=cell_size)
    drone.wait_ready()

    log = JsonlLog(RUNS / f"{time.strftime('%Y%m%d-%H%M%S')}-{a.policy}.jsonl")
    observers: list[FlightObserver] = [log]
    panel = None
    if a.panel_port:
        panel = Panel(a.panel_port)
        print(f"live decision panel: {panel.url}", flush=True)
        observers.append(PanelObserver(panel.publish))
    observers.append(ConsoleObserver())

    Flight(drone, policy, maze, a.policy, entry.label(a.ckpt), a.max_steps, observers).run()
    print(f"log: {log.path}")
    sys.stdout.flush()
    if panel and not a.exit:
        _keep_serving(panel)
    os._exit(0)  # skip interpreter teardown: gz-transport callbacks + upb assert on exit


if __name__ == "__main__":
    main()
