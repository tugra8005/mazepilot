"""Fly one episode in Gazebo: LiDAR -> Observation -> decision maker -> safety layer -> flight.

  GZ_IP=127.0.0.1 python -m mazepilot.fly --policy expert
  GZ_IP=127.0.0.1 python -m mazepilot.fly --policy brain              # fine-tuned TinyStories-8M
  GZ_IP=127.0.0.1 python -m mazepilot.fly --policy brain --no-mask    # model may pick walls; safety layer refuses

Each decision is logged to runs/<timestamp>-<policy>.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

from .control import DroneLink
from .explorer import Explorer, Observation, expert_policy, wall_follower_policy
from .prompt import render
from .world import ROOT, load_maze


def _deterministic(fn):
    def policy(obs: Observation) -> tuple[str, dict[str, float] | None]:
        return fn(obs), None
    return policy


def make_policy(name: str, ckpt: Path, mask_walls: bool):
    if name == "expert":
        return _deterministic(expert_policy)
    if name == "wall":
        return _deterministic(wall_follower_policy)
    if name == "brain":
        from .brain import Brain  # torch import only when needed
        return Brain(ckpt, mask_walls=mask_walls).decide
    raise SystemExit(f"unknown policy {name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="expert", choices=["expert", "wall", "brain"])
    ap.add_argument("--maze", type=Path, default=ROOT / "worlds" / "generated" / "maze.json")
    ap.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints" / "brain-8m")
    ap.add_argument("--no-mask", action="store_true", help="do not hide walled directions from the model")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--panel-port", type=int, default=8770, help="live decision page; 0 = off")
    ap.add_argument("--exit", action="store_true", help="quit right after landing (default: keep the panel up)")
    a = ap.parse_args()

    maze, cell = load_maze(a.maze)
    optimal = len(maze.shortest_path()) - 1
    max_steps = a.max_steps or 4 * maze.width * maze.height
    policy = make_policy(a.policy, a.ckpt, not a.no_mask)

    drone = DroneLink(cell_size=cell)
    drone.wait_ready()
    start = drone.current_cell()
    if start != maze.start:
        print(f"warning: drone is in {start}, maze start is {maze.start}", file=sys.stderr)

    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    log_path = runs / f"{time.strftime('%Y%m%d-%H%M%S')}-{a.policy}.jsonl"
    log = log_path.open("w")

    panel = None
    if a.panel_port:
        from .panel import Panel
        panel = Panel(a.panel_port)
        print(f"live decision panel: {panel.url}", flush=True)
    labels = {"brain": f"TinyStories-8M decision model ({a.ckpt.name})", "expert": "rule-based expert",
              "wall": "right-hand wall follower"}

    def emit(event: dict) -> None:
        if panel:
            panel.publish(event)

    emit({"type": "init", "width": maze.width, "height": maze.height, "start": list(start),
          "goal": list(maze.goal), "optimal": optimal, "policy": a.policy, "policy_label": labels[a.policy]})
    print("takeoff ... ", end="", flush=True)
    print("ok" if drone.takeoff() else "slow (continuing)")
    ex = Explorer(goal=maze.goal, cell=start)
    steps = refusals = perception_errors = 0
    t_start = time.monotonic()
    reached = False
    while steps < max_steps:
        sensed = drone.open_dirs()
        truth = maze.open_dirs(ex.cell)
        if sorted(sensed) != sorted(truth):
            perception_errors += 1
        obs = ex.observe(sensed)
        if obs.at_goal:
            reached = True
            emit({"type": "arrived", "cell": list(obs.cell), "sensed": sensed})
            break
        t0 = time.monotonic()
        action, probs = policy(obs)
        think_ms = (time.monotonic() - t0) * 1000
        decision = {"step": steps + 1, "cell": list(obs.cell), "sensed": sensed, "action": action,
                    "probs": probs, "think_ms": round(think_ms, 1), "prompt": render(obs)}
        emit({"type": "decision", **decision})
        moved, reason = drone.fly_to_neighbour(action)
        steps += 1
        if moved:
            ex.moved(action)
            actual = drone.current_cell()
            if actual != ex.cell:  # trust the drone's position over dead reckoning
                print(f"  drift: expected {ex.cell}, odometry says {actual}", file=sys.stderr)
        else:
            refusals += 1
        rec = {
            "step": steps,
            "obs": asdict(obs),
            "sensed": sensed,
            "truth": truth,
            "action": action,
            "probs": probs,
            "think_ms": round(think_ms, 1),
            "moved": moved,
            "reason": reason,
            "pose": [round(drone.state.x, 2), round(drone.state.y, 2), round(drone.state.z, 2)],
        }
        log.write(json.dumps(rec) + "\n")
        log.flush()
        emit({"type": "result", **decision, "moved": moved, "reason": reason})
        p = "" if probs is None else "  " + " ".join(f"{k[0].upper()}={v:.2f}" for k, v in probs.items())
        print(f"{steps:3d} {obs.cell} open={','.join(d[0].upper() for d in sensed):8s} -> {action:5s} "
              f"{'ok' if moved else reason}{p}  ({think_ms:.0f} ms)", flush=True)

    elapsed = time.monotonic() - t_start
    drone.land()
    summary = {
        "summary": True,
        "policy": a.policy,
        "reached_goal": reached,
        "moves": steps,
        "optimal": optimal,
        "refusals": refusals,
        "perception_errors": perception_errors,
        "seconds": round(elapsed, 1),
    }
    log.write(json.dumps(summary) + "\n")
    log.close()
    print(json.dumps(summary))
    print(f"log: {log_path}")
    emit({"type": "summary", **summary})
    sys.stdout.flush()
    if panel and not a.exit:
        print(f"panel stays up at {panel.url} - Ctrl-C to quit", flush=True)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
    os._exit(0)  # skip interpreter teardown: gz-transport callbacks + upb assert on exit


if __name__ == "__main__":
    main()
