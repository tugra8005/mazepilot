"""Score a trained checkpoint: single decisions, whole mazes, baselines, latency."""

from __future__ import annotations

import json
import random
import statistics
import time
from collections.abc import Sequence
from pathlib import Path

from .brain import BASE_MODEL, Brain
from .dataset import TEST_SEEDS, Example, held_out, maze_for, training_examples, validation_examples
from .episode import run_episode, run_lockstep, summarise
from .explorer import ACTIONS, Observation
from .maze import Maze
from .policies import LookupPolicy, Policy, RandomPolicy, RulePolicy, expert_policy, wall_follower_policy
from .prompt import render
from .scenarios import scenario_mazes

BATCH = 256


def decision_metrics(brain: Brain, data: list[Example]) -> dict:
    correct = walls = 0
    conf_right, conf_wrong = [], []
    for i in range(0, len(data), BATCH):
        chunk = data[i:i + BATCH]
        p = brain.probs_batch([o for o, _ in chunk])
        for (o, y), k, confidence in zip(chunk, p.argmax(-1).tolist(), p.max(-1).values.tolist()):
            correct += k == y
            walls += ACTIONS[k] not in o.open
            (conf_right if k == y else conf_wrong).append(confidence)
    return {
        "accuracy": round(correct / len(data), 4),
        "wall_choice_rate": round(walls / len(data), 4),
        "mean_conf_when_right": round(statistics.mean(conf_right), 3) if conf_right else None,
        "mean_conf_when_wrong": round(statistics.mean(conf_wrong), 3) if conf_wrong else None,
        "n": len(data),
    }


def fly_model(brain: Brain, mazes: Sequence[Maze]) -> dict:
    """Whole mazes in lockstep, also counting how often the model chooses what the expert would."""
    agreed: list[bool] = []

    def compare(obs: Observation, action: str) -> None:
        agreed.append(action == expert_policy(obs))

    results = run_lockstep(mazes, brain, on_step=compare)
    return {
        **summarise(results),
        "agreement_with_expert": round(sum(agreed) / max(len(agreed), 1), 4),
        "decisions": len(agreed),
    }


def fly_policy(policy: Policy, mazes: Sequence[Maze]) -> dict:
    return {**summarise([run_episode(m, policy) for m in mazes]), "episodes": len(mazes)}


def latency_ms(policy: Policy, observations: Sequence[Observation]) -> float:
    t = time.perf_counter()
    for o in observations:
        policy.decide(o)
    return round((time.perf_counter() - t) / len(observations) * 1000, 2)


def write_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1) + "\n")


def _test_layouts() -> dict[str, list[Maze]]:
    return {
        "random": [maze_for(s, "random") for s in TEST_SEEDS],
        "sw_ne": [maze_for(s, "sw_ne") for s in TEST_SEEDS],
        "big_14x14": scenario_mazes("big_14x14_random_corners", len(TEST_SEEDS)),
    }


def _baselines(eps: float) -> dict[str, Policy]:
    guess = RandomPolicy(random.Random(0))
    table = {render(o): y for o, y in training_examples(eps)}
    return {
        "expert": RulePolicy(expert_policy),
        "lookup_table_of_training_data": LookupPolicy(table, fallback=guess),
        "wall_follower": RulePolicy(wall_follower_policy),
        "random_open": guess,
    }


def _score_model(brain: Brain, val_set: list[Example], unseen: list[Example], layouts: dict[str, list[Maze]]) -> dict:
    variants = {"unmasked": brain.with_mask(False), "masked": brain.with_mask(True)}
    return {
        "decisions": {k: decision_metrics(b, val_set) for k, b in variants.items()},
        "decisions_held_out_prompts": {k: decision_metrics(b, unseen) for k, b in variants.items()},
        **{f"closed_loop_{layout}_{k}": fly_model(variants[k], mazes)
           for layout, mazes in layouts.items() for k in ("masked", "unmasked")},
    }


def evaluate(ckpt: Path, out: Path, eps: float, include_base: bool = True) -> dict:
    t0 = time.time()
    val_set = validation_examples(eps)
    unseen = [(o, y) for o, y in val_set if held_out(render(o))]
    layouts = _test_layouts()
    report: dict = {"checkpoint": ckpt.name,
                    "test_mazes": f"seeds {TEST_SEEDS.start}-{TEST_SEEDS.stop - 1}",
                    "val_states": len(val_set), "val_states_held_out_of_training": len(unseen)}

    finetuned = Brain(ckpt)
    models = {"tinystories_finetuned": finetuned}
    if include_base:
        models["tinystories_base_zero_shot"] = Brain(BASE_MODEL)
    for name, brain in models.items():
        report[name] = _score_model(brain, val_set, unseen, layouts)
        print(name, json.dumps(report[name], indent=1), flush=True)

    for name, policy in _baselines(eps).items():
        report[name] = {f"closed_loop_{layout}": fly_policy(policy, mazes) for layout, mazes in layouts.items()}
        print(name, report[name])

    report["latency_ms_per_decision_cpu"] = latency_ms(finetuned, [o for o, _ in val_set[:200]])
    report["eval_seconds"] = round(time.time() - t0)
    write_report(report, out)
    print(f"latency {report['latency_ms_per_decision_cpu']} ms/decision; wrote {out}")
    return report
