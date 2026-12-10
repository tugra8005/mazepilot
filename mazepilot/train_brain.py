"""Fine-tune TinyStories-8M into a 4-way decision model and evaluate it.

Data: grid-maze episodes. The behaviour policy follows the expert, but with
probability `eps` takes a random open direction instead, so the data covers
states the expert alone would never visit. Every visited state is labelled
with the expert's choice. Train, validation and test use disjoint maze seeds.

Loss: cross-entropy over the four action-token logits at the last position,
without wall masking (the model has to learn walls from the text itself).

  python -m mazepilot.train_brain                # train + evaluate
  python -m mazepilot.train_brain --eval-only    # evaluate the saved checkpoint
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from collections.abc import Callable

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .brain import BASE_MODEL, DEFAULT_CKPT, ROOT, Brain, action_logits
from .explorer import ACTIONS, Explorer, Observation, expert_policy, run_grid_episode, wall_follower_policy
from .maze import generate
from .prompt import render

SIZES = (4, 5, 6, 7, 8, 9, 10)
LOOPS = (0.0, 0.1, 0.2)
TRAIN_SEEDS = range(0, 3000)
VAL_SEEDS = range(50_000, 50_300)
TEST_SEEDS = range(90_000, 90_200)


def maze_for(seed: int):
    rng = random.Random(seed * 7919 + 1)
    w, h = rng.choice(SIZES), rng.choice(SIZES)
    return generate(w, h, seed, rng.choice(LOOPS))


def collect(seeds: range, eps: float) -> list[tuple[Observation, int]]:
    """(observation, expert action index), deduplicated."""
    out: dict[str, tuple[Observation, int]] = {}
    for seed in seeds:
        maze = maze_for(seed)
        rng = random.Random(seed)
        ex = Explorer(goal=maze.goal, cell=maze.start)
        for _ in range(4 * maze.width * maze.height):
            obs = ex.observe(maze.open_dirs(ex.cell))
            if obs.at_goal:
                break
            label = expert_policy(obs)
            out[render(obs)] = (obs, ACTIONS.index(label))
            act = rng.choice(obs.open) if rng.random() < eps else label
            ex.moved(act)
    return list(out.values())


# ---------------------------------------------------------------- training

def train(args) -> None:
    torch.manual_seed(0)
    t0 = time.time()
    train_set = collect(TRAIN_SEEDS, args.eps)
    val_set = collect(VAL_SEEDS, args.eps)
    print(f"data: {len(train_set)} train / {len(val_set)} val unique states ({time.time() - t0:.0f}s)")

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL)
    action_ids = torch.tensor([tok.encode(" " + a)[0] for a in ACTIONS])

    def batches(data, bs, shuffle):
        idx = list(range(len(data)))
        if shuffle:
            random.shuffle(idx)
        for i in range(0, len(idx), bs):
            chunk = [data[j] for j in idx[i:i + bs]]
            enc = tok([render(o) for o, _ in chunk], return_tensors="pt", padding=True)
            yield enc, torch.tensor([y for _, y in chunk])


    steps_total = args.epochs * math.ceil(len(train_set) / args.bs)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warm = max(1, steps_total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.05, 1 - s / steps_total))

    step = 0
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for enc, y in batches(train_set, args.bs, True):
            loss = torch.nn.functional.cross_entropy(action_logits(model, enc, action_ids), y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
            step += 1
            if step % 100 == 0:
                print(f"  step {step}/{steps_total} loss {statistics.mean(losses[-100:]):.4f} ({time.time() - t0:.0f}s)", flush=True)
        model.eval()
        correct = n = 0
        with torch.no_grad():
            for enc, y in batches(val_set, 256, False):
                correct += (action_logits(model, enc, action_ids).argmax(-1) == y).sum().item()
                n += len(y)
        print(f"epoch {epoch + 1}: train loss {statistics.mean(losses):.4f}, val accuracy {correct / n:.4f}", flush=True)

    DEFAULT_CKPT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(DEFAULT_CKPT)
    tok.save_pretrained(DEFAULT_CKPT)
    (DEFAULT_CKPT / "train_info.json").write_text(json.dumps({
        "base_model": BASE_MODEL, "train_states": len(train_set), "val_states": len(val_set),
        "epochs": args.epochs, "batch_size": args.bs, "lr": args.lr, "eps": args.eps,
        "seconds": round(time.time() - t0),
    }, indent=1))
    print(f"saved {DEFAULT_CKPT} ({time.time() - t0:.0f}s)")


# ---------------------------------------------------------------- evaluation

def decision_metrics(brain: Brain, data: list[tuple[Observation, int]]) -> dict:
    out = {}
    for mask in (False, True):
        correct = walls = n = 0
        conf_right, conf_wrong = [], []
        for i in range(0, len(data), 256):
            chunk = data[i:i + 256]
            p = brain.probs_batch([o for o, _ in chunk], mask_walls=mask)
            pred = p.argmax(-1).tolist()
            top = p.max(-1).values.tolist()
            for (o, y), k, c in zip(chunk, pred, top):
                n += 1
                correct += k == y
                walls += ACTIONS[k] not in o.open
                (conf_right if k == y else conf_wrong).append(c)
        key = "masked" if mask else "unmasked"
        out[key] = {
            "accuracy": round(correct / n, 4),
            "wall_choice_rate": round(walls / n, 4),
            "mean_conf_when_right": round(statistics.mean(conf_right), 3) if conf_right else None,
            "mean_conf_when_wrong": round(statistics.mean(conf_wrong), 3) if conf_wrong else None,
            "n": n,
        }
    return out


def closed_loop(policy: Callable[[Observation], str], seeds: range) -> dict:
    res = [run_grid_episode(maze_for(s), policy) for s in seeds]
    ok = [r for r in res if r.success]
    return {
        "success_rate": round(len(ok) / len(res), 4),
        "moves_over_optimal": round(statistics.mean(r.steps / r.optimal for r in ok), 3) if ok else None,
        "wall_hits_per_episode": round(statistics.mean(r.wall_hits for r in res), 3),
        "episodes": len(res),
    }


def evaluate(args) -> None:
    t0 = time.time()
    val_set = collect(VAL_SEEDS, args.eps)
    report: dict = {"test_mazes": f"seeds {TEST_SEEDS.start}-{TEST_SEEDS.stop - 1}",
                    "val_states": len(val_set)}

    brains = {"tinystories_finetuned": Brain(DEFAULT_CKPT)}
    if not args.skip_base:
        brains["tinystories_base_zero_shot"] = Brain(BASE_MODEL)
    for name, b in brains.items():
        report[name] = {"decisions": decision_metrics(b, val_set)}
        for mask in (True, False):
            pol = lambda o, b=b, m=mask: ACTIONS[int(b.probs_batch([o], mask_walls=m)[0].argmax())]
            report[name]["closed_loop_" + ("masked" if mask else "unmasked")] = closed_loop(pol, TEST_SEEDS)
        print(name, json.dumps(report[name], indent=1), flush=True)

    rng = random.Random(0)
    report["expert"] = closed_loop(expert_policy, TEST_SEEDS)
    report["wall_follower"] = closed_loop(wall_follower_policy, TEST_SEEDS)
    report["random_open"] = closed_loop(lambda o: rng.choice(o.open), TEST_SEEDS)
    for k in ("expert", "wall_follower", "random_open"):
        print(k, report[k])

    # decision latency, batch of 1 on CPU
    b = brains["tinystories_finetuned"]
    obs = [o for o, _ in val_set[:200]]
    t = time.perf_counter()
    for o in obs:
        b.decide(o)
    report["latency_ms_per_decision_cpu"] = round((time.perf_counter() - t) / len(obs) * 1000, 2)
    report["eval_seconds"] = round(time.time() - t0)
    out = ROOT / "runs" / "brain_eval.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(f"latency {report['latency_ms_per_decision_cpu']} ms/decision; wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--eps", type=float, default=0.2)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--skip-base", action="store_true")
    args = ap.parse_args()
    if not args.eval_only:
        train(args)
    evaluate(args)


if __name__ == "__main__":
    main()
