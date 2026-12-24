"""Fly the decision model through every scenario in scenarios.py.

  python -m mazepilot.stress                                        # writes results/stress.json
  python -m mazepilot.stress --ckpt checkpoints/other --out results/other.json
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from .brain import Brain
from .evaluation import fly_model, fly_policy, write_report
from .maze import Maze
from .paths import DEFAULT_CKPT, RESULTS
from .policies import RulePolicy, expert_policy, wall_follower_policy
from .scenarios import SCENARIOS, scenario_mazes

MAZES_PER_SCENARIO = 200


def compare(brain: Brain, mazes: list[Maze]) -> dict:
    return {
        "brain_masked": fly_model(brain.with_mask(True), mazes),
        "brain_unmasked": fly_model(brain.with_mask(False), mazes),
        "expert": fly_policy(RulePolicy(expert_policy), mazes),
        "wall_follower": fly_policy(RulePolicy(wall_follower_policy), mazes),
    }


def _line(name: str, row: dict, seconds: float) -> str:
    b, u, e, w = (row[k] for k in ("brain_masked", "brain_unmasked", "expert", "wall_follower"))
    return (f"{name:24s} brain {b['success_rate']:.3f} (agree {b['agreement_with_expert']:.4f}, "
            f"x{b['moves_over_optimal']})  unmasked {u['success_rate']:.3f} walls/ep {u['wall_hits_per_episode']}  "
            f"expert {e['success_rate']:.3f} x{e['moves_over_optimal']}  "
            f"wall-follower {w['success_rate']:.3f}  ({seconds:.0f}s)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--out", type=Path, default=RESULTS / "stress.json")
    a = ap.parse_args()
    brain = Brain(a.ckpt)
    report: dict = {"mazes_per_condition": MAZES_PER_SCENARIO}
    t0 = time.time()
    for name in SCENARIOS:
        report[name] = compare(brain, scenario_mazes(name, MAZES_PER_SCENARIO))
        print(_line(name, report[name], time.time() - t0), flush=True)
    write_report(report, a.out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
