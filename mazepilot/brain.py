"""TinyStories-sized LM used as a typed decision model.

One forward pass over the prompt; the logits of the four action tokens at the
last position are turned into a probability distribution over
{north, east, south, west}. No text is generated, so the output is always one
of the four actions plus its probabilities.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .explorer import ACTIONS, Observation
from .prompt import render

BASE_MODEL = "roneneldan/TinyStories-8M"
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CKPT = ROOT / "checkpoints" / "brain-8m"


def action_logits(model, enc, action_ids: torch.Tensor) -> torch.Tensor:
    """Logits of the four action tokens at each sequence's last real position, shape (B, 4).

    Equivalent to model(**enc).logits[b, last, action_ids] but skips the
    50k-way vocabulary projection at every position.
    """
    hidden = model.base_model(**enc).last_hidden_state           # (B, T, H)
    last = enc["attention_mask"].sum(1) - 1                       # right padding
    h = hidden[torch.arange(hidden.size(0), device=hidden.device), last]
    head = model.get_output_embeddings()
    logits = h @ head.weight[action_ids].T
    if getattr(head, "bias", None) is not None:
        logits = logits + head.bias[action_ids]
    return logits


class Brain:
    def __init__(self, path: str | Path = DEFAULT_CKPT, mask_walls: bool = True, device: str = "cpu"):
        path = str(path)
        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(path).to(device).eval()
        self.device = device
        self.mask_walls = mask_walls
        self.action_ids = torch.tensor([self.tok.encode(" " + a)[0] for a in ACTIONS], device=device)

    @torch.no_grad()
    def probs_batch(self, observations: list[Observation], mask_walls: bool | None = None) -> torch.Tensor:
        mask_walls = self.mask_walls if mask_walls is None else mask_walls
        enc = self.tok([render(o) for o in observations], return_tensors="pt", padding=True).to(self.device)
        logits = action_logits(self.model, enc, self.action_ids)  # (B, 4)
        if mask_walls:
            allowed = torch.tensor([[a in o.open for a in ACTIONS] for o in observations], device=self.device)
            logits = logits.masked_fill(~allowed, -math.inf)
        return logits.softmax(-1)

    def decide(self, obs: Observation) -> tuple[str, dict[str, float]]:
        p = self.probs_batch([obs])[0].tolist()
        probs = {a: round(v, 4) for a, v in zip(ACTIONS, p)}
        return max(probs, key=probs.__getitem__), probs
