"""Stress-test the decision model on mazes unlike its training data.

Training mazes: sizes 4-10, loop density 0 / 0.1 / 0.2, start in the south-west
corner, goal in the north-east corner, seeds 0-2999. Each condition below
changes one or more of those. Episodes in a condition run in lockstep so each
step is one batched forward pass.

  python -m mazepilot.stress
"""

from __future__ import annotations

import json
import random
import statistics
import time

from .brain import DEFAULT_CKPT, ROOT, Brain
from .explorer import ACTIONS, Explorer, expert_policy, run_grid_episode, wall_follower_policy
from .maze import Maze, generate

N = 200


def _corners(w: int, h: int) -> list[tuple[int, int]]:
    return [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]


def condition_mazes(name: str) -> list[Maze]:
    out = []
    for i in range(N):
        seed = 700_000 + i
        rng = random.Random(seed)
        w, h = rng.randint(4, 10), rng.randint(4, 10)
        if name == "unseen_seeds_loops_0.3":
            out.append(generate(w, h, seed, 0.3))
        elif name == "goal_sw_start_ne":
            out.append(generate(w, h, seed, 0.15, start=(w - 1, h - 1), goal=(0, 0)))
        elif name == "random_corners":
            s, g = rng.sample(_corners(w, h), 2)
            out.append(generate(w, h, seed, 0.15, start=s, goal=g))
        elif name == "random_cells":
            cells = [(x, y) for x in range(w) for y in range(h)]
            s, g = rng.sample(cells, 2)
            out.append(generate(w, h, seed, 0.15, start=s, goal=g))
        elif name == "big_14x14":
            out.append(generate(14, 14, seed, 0.15))
        else:
            raise ValueError(name)
    return out


def run_brain_lockstep(brain: Brain, mazes: list[Maze], mask: bool) -> dict:
    exs = [Explorer(goal=m.goal, cell=m.start) for m in mazes]
    steps = [0] * len(mazes)
    hits = [0] * len(mazes)
    limit = [4 * m.width * m.height for m in mazes]
    done = [False] * len(mazes)
    agree = total = 0
    while not all(done):
        active, obs = [], []
        for i, (m, ex) in enumerate(zip(mazes, exs)):
            if done[i]:
                continue
            o = ex.observe(m.open_dirs(ex.cell))
            if o.at_goal or steps[i] >= limit[i]:
                done[i] = True
                continue
            active.append(i)
            obs.append(o)
        if not active:
            break
        probs = brain.probs_batch(obs, mask_walls=mask)
        for i, o, p in zip(active, obs, probs):
            a = ACTIONS[int(p.argmax())]
            agree += a == expert_policy(o)
            total += 1
            steps[i] += 1
            if a in o.open:
                exs[i].moved(a)
            else:
                hits[i] += 1
    ok = [i for i, m in enumerate(mazes) if exs[i].cell == m.goal]
    opt = [len(m.shortest_path()) - 1 for m in mazes]
    return {
        "success_rate": round(len(ok) / len(mazes), 3),
        "moves_over_optimal": round(statistics.mean(steps[i] / opt[i] for i in ok), 3) if ok else None,
        "wall_hits_per_episode": round(statistics.mean(hits), 3),
        "agreement_with_expert": round(agree / max(total, 1), 4),
        "decisions": total,
    }


def run_simple(policy, mazes: list[Maze]) -> dict:
    res = [run_grid_episode(m, policy) for m in mazes]
    ok = [r for r in res if r.success]
    return {
        "success_rate": round(len(ok) / len(res), 3),
        "moves_over_optimal": round(statistics.mean(r.steps / r.optimal for r in ok), 3) if ok else None,
    }


def main() -> None:
    brain = Brain(DEFAULT_CKPT)
    report = {}
    t0 = time.time()
    for name in ("unseen_seeds_loops_0.3", "big_14x14", "goal_sw_start_ne", "random_corners", "random_cells"):
        mazes = condition_mazes(name)
        row = {
            "brain_masked": run_brain_lockstep(brain, mazes, mask=True),
            "brain_unmasked": run_brain_lockstep(brain, mazes, mask=False),
            "expert": run_simple(expert_policy, mazes),
            "wall_follower": run_simple(wall_follower_policy, mazes),
        }
        report[name] = row
        b, u = row["brain_masked"], row["brain_unmasked"]
        print(f"{name:24s} brain {b['success_rate']:.3f} (agree {b['agreement_with_expert']:.4f}, "
              f"x{b['moves_over_optimal']})  unmasked {u['success_rate']:.3f} walls/ep {u['wall_hits_per_episode']}  "
              f"expert {row['expert']['success_rate']:.3f} x{row['expert']['moves_over_optimal']}  "
              f"wall-follower {row['wall_follower']['success_rate']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    out = ROOT / "runs" / "stress.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
