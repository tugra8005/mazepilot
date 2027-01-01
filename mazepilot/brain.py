"""TinyStories-sized LM used as a typed decision model.

One forward pass over the prompt; the logits of the four action tokens at the
last position are turned into a probability distribution over
{north, east, south, west}. No text is generated, so the output is always one
of the four actions plus its probabilities.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .explorer import ACTIONS, Observation
from .paths import DEFAULT_CKPT
from .policies import Decision
from .prompt import render

BASE_MODEL = "roneneldan/TinyStories-8M"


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


def action_token_ids(tok) -> torch.Tensor:
    return torch.tensor([tok.encode(" " + a)[0] for a in ACTIONS])


class Brain:
    """The language model as a policy (see policies.BatchPolicy)."""

    def __init__(self, path: str | Path = DEFAULT_CKPT, mask_walls: bool = True, device: str = "cpu"):
        path = str(path)
        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(path).to(device).eval()
        self.device = device
        self.mask_walls = mask_walls
        self.action_ids = action_token_ids(self.tok).to(device)

    def with_mask(self, mask_walls: bool) -> Brain:
        """The same model (shared weights) with wall masking on or off."""
        other = copy.copy(self)
        other.mask_walls = mask_walls
        return other

    @torch.no_grad()
    def probs_batch(self, observations: list[Observation]) -> torch.Tensor:
        enc = self.tok([render(o) for o in observations], return_tensors="pt", padding=True).to(self.device)
        logits = action_logits(self.model, enc, self.action_ids)  # (B, 4)
        if self.mask_walls:
            allowed = torch.tensor([[a in o.open for a in ACTIONS] for o in observations], device=self.device)
            logits = logits.masked_fill(~allowed, -math.inf)
        return logits.softmax(-1)

    def decide_batch(self, observations: list[Observation]) -> list[Decision]:
        # choose before rounding, so near-equal probabilities cannot turn into a tie
        return [Decision(ACTIONS[max(range(len(ACTIONS)), key=p.__getitem__)],
                         {a: round(v, 4) for a, v in zip(ACTIONS, p)})
                for p in self.probs_batch(observations).tolist()]

    def decide(self, obs: Observation) -> Decision:
        return self.decide_batch([obs])[0]
