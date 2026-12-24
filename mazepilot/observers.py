"""Who listens to a flight: the terminal, the log file and the browser panel."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from .explorer import Observation
from .flight import Choice, FlightObserver, FlightPlan, FlightSummary, Move
from .maze import Cell
from .prompt import render


class ConsoleObserver(FlightObserver):
    def on_start(self, plan: FlightPlan) -> None:
        if plan.start != plan.maze.start:
            print(f"warning: drone is in {plan.start}, maze start is {plan.maze.start}", file=sys.stderr)
        print("takeoff ... ", end="", flush=True)

    def on_takeoff(self, ok: bool) -> None:
        print("ok" if ok else "slow (continuing)")

    def on_drift(self, expected: Cell, actual: Cell) -> None:
        print(f"  drift: expected {expected}, odometry says {actual}", file=sys.stderr)

    def on_move(self, move: Move) -> None:
        c = move.choice
        probs = c.decision.probs
        p = "" if probs is None else "  " + " ".join(f"{k[0].upper()}={v:.2f}" for k, v in probs.items())
        print(f"{c.step:3d} {c.obs.cell} open={','.join(d[0].upper() for d in c.obs.open):8s} -> "
              f"{c.decision.action:5s} {'ok' if move.moved else move.reason}{p}  ({c.think_ms:.0f} ms)", flush=True)

    def on_end(self, summary: FlightSummary) -> None:
        print(json.dumps({"summary": True, **asdict(summary)}))


class JsonlLog(FlightObserver):
    """One line per move, then one summary line. Flushed per move, so a crash keeps what was flown."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.file = path.open("w")

    def _write(self, record: dict) -> None:
        self.file.write(json.dumps(record) + "\n")
        self.file.flush()

    def on_move(self, move: Move) -> None:
        c = move.choice
        self._write({
            "step": c.step,
            "obs": asdict(c.obs),
            "sensed": c.obs.open,
            "truth": c.truth,
            "action": c.decision.action,
            "probs": c.decision.probs,
            "think_ms": c.think_ms,
            "moved": move.moved,
            "reason": move.reason,
            "pose": move.pose,
        })

    def on_end(self, summary: FlightSummary) -> None:
        self._write({"summary": True, **asdict(summary)})
        self.file.close()


class PanelObserver(FlightObserver):
    """Turns flight events into the JSON messages panel.html understands."""

    def __init__(self, publish: Callable[[dict], None]):
        self.publish = publish

    @staticmethod
    def _choice(c: Choice) -> dict:
        return {"step": c.step, "cell": c.obs.cell, "sensed": c.obs.open, "action": c.decision.action,
                "probs": c.decision.probs, "think_ms": c.think_ms, "prompt": render(c.obs)}

    def on_start(self, plan: FlightPlan) -> None:
        self.publish({"type": "init", "width": plan.maze.width, "height": plan.maze.height, "start": plan.start,
                      "goal": plan.maze.goal, "optimal": plan.optimal, "policy": plan.policy_name,
                      "policy_label": plan.policy_label})

    def on_choice(self, choice: Choice) -> None:
        self.publish({"type": "decision", **self._choice(choice)})

    def on_move(self, move: Move) -> None:
        self.publish({"type": "result", **self._choice(move.choice), "moved": move.moved, "reason": move.reason})

    def on_arrival(self, obs: Observation) -> None:
        self.publish({"type": "arrived", "cell": obs.cell, "sensed": obs.open})

    def on_end(self, summary: FlightSummary) -> None:
        self.publish({"type": "summary", "summary": True, **asdict(summary)})
