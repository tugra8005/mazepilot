"""Fine-tune TinyStories-8M into a 4-way decision model, then evaluate it.

Data: see dataset.py. Loss: cross-entropy over the four action-token logits at
the last position, without wall masking (the model has to learn walls from the
text itself).

  python -m mazepilot.train_brain                # train + evaluate
  python -m mazepilot.train_brain --eval-only    # evaluate the saved checkpoint
  python -m mazepilot.train_brain --init checkpoints/brain-8m-v0.1   # continue from another checkpoint
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import dataset
from .brain import BASE_MODEL, action_logits, action_token_ids
from .dataset import Example
from .evaluation import evaluate
from .paths import DEFAULT_CKPT, RESULTS
from .prompt import render


@dataclass(frozen=True)
class TrainConfig:
    init: str = BASE_MODEL       # weights to start from
    ckpt: Path = DEFAULT_CKPT    # where to save
    epochs: int = 2
    batch_size: int = 64
    lr: float = 5e-4
    eps: float = 0.2


class Trainer:
    def __init__(self, cfg: TrainConfig):
        torch.manual_seed(0)
        self.cfg = cfg
        self.started = time.time()
        self.tok = AutoTokenizer.from_pretrained(cfg.init)
        self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(cfg.init)
        self.action_ids = action_token_ids(self.tok)
        self.shuffler = random.Random(0)

    def seconds(self) -> float:
        return time.time() - self.started

    def _batches(self, data: list[Example], size: int, shuffle: bool) -> Iterator[tuple]:
        idx = list(range(len(data)))
        if shuffle:
            self.shuffler.shuffle(idx)
        for i in range(0, len(idx), size):
            chunk = [data[j] for j in idx[i:i + size]]
            enc = self.tok([render(o) for o, _ in chunk], return_tensors="pt", padding=True)
            yield enc, torch.tensor([y for _, y in chunk])

    def fit(self, train_set: list[Example], val_set: list[Example]) -> None:
        cfg = self.cfg
        steps_total = cfg.epochs * math.ceil(len(train_set) / cfg.batch_size)
        warm = max(1, steps_total // 20)
        opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warm) * max(0.05, 1 - s / steps_total))
        step = 0
        for epoch in range(cfg.epochs):
            self.model.train()
            losses = []
            for enc, y in self._batches(train_set, cfg.batch_size, shuffle=True):
                loss = torch.nn.functional.cross_entropy(action_logits(self.model, enc, self.action_ids), y)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                sched.step()
                losses.append(loss.item())
                step += 1
                if step % 100 == 0:
                    print(f"  step {step}/{steps_total} loss {statistics.mean(losses[-100:]):.4f} "
                          f"({self.seconds():.0f}s)", flush=True)
            print(f"epoch {epoch + 1}: train loss {statistics.mean(losses):.4f}, "
                  f"val accuracy {self.accuracy(val_set):.4f}", flush=True)

    @torch.no_grad()
    def accuracy(self, data: list[Example]) -> float:
        self.model.eval()
        correct = sum((action_logits(self.model, enc, self.action_ids).argmax(-1) == y).sum().item()
                      for enc, y in self._batches(data, 256, shuffle=False))
        return correct / len(data)

    def save(self, train_states: int, val_states: int) -> None:
        cfg = self.cfg
        cfg.ckpt.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(cfg.ckpt)
        self.tok.save_pretrained(cfg.ckpt)
        (cfg.ckpt / "train_info.json").write_text(json.dumps({
            "base_model": BASE_MODEL, "init": str(cfg.init), "train_mazes": len(dataset.TRAIN_SEEDS),
            "train_states": train_states, "val_states": val_states, "epochs": cfg.epochs,
            "batch_size": cfg.batch_size, "lr": cfg.lr, "eps": cfg.eps, "seconds": round(self.seconds()),
        }, indent=1))
        print(f"saved {cfg.ckpt} ({self.seconds():.0f}s)")


def train(cfg: TrainConfig) -> None:
    t0 = time.time()
    train_set = dataset.training_examples(cfg.eps)
    val_set = dataset.validation_examples(cfg.eps)
    print(f"data: {len(train_set)} train / {len(val_set)} val unique states ({time.time() - t0:.0f}s)")
    trainer = Trainer(cfg)
    trainer.fit(train_set, val_set)
    trainer.save(len(train_set), len(val_set))


def main() -> None:
    d = TrainConfig()
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=d.epochs)
    ap.add_argument("--bs", type=int, default=d.batch_size)
    ap.add_argument("--lr", type=float, default=d.lr)
    ap.add_argument("--eps", type=float, default=d.eps)
    ap.add_argument("--init", default=d.init, help="weights to start from: a model name or a checkpoint folder")
    ap.add_argument("--ckpt", type=Path, default=d.ckpt, help="checkpoint to save to and evaluate")
    ap.add_argument("--out", type=Path, default=RESULTS / "brain_eval.json")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--skip-base", action="store_true")
    a = ap.parse_args()
    if not a.eval_only:
        train(TrainConfig(init=a.init, ckpt=a.ckpt, epochs=a.epochs, batch_size=a.bs, lr=a.lr, eps=a.eps))
    evaluate(a.ckpt, a.out, a.eps, include_base=not a.skip_base)


if __name__ == "__main__":
    main()
