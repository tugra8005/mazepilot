"""Decision makers behind one interface (Strategy).

Everything that chooses a direction is a `Policy`: the language model, the expert
rule, the wall follower and the evaluation baselines. Flights and grid episodes
only know this interface. `POLICIES` names the ones a flight can use; to add one,
register it there.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .explorer import ACTIONS, Observation
from .maze import DIRS, OPPOSITE
from .prompt import render


@dataclass(frozen=True)
class Decision:
    action: str
    probs: dict[str, float] | None = None  # None: the policy has no probabilities


class Policy(Protocol):
    def decide(self, obs: Observation) -> Decision: ...


class BatchPolicy(Policy, Protocol):
    """A policy that answers many observations faster together than one by one."""

    def decide_batch(self, observations: list[Observation]) -> list[Decision]: ...


# ---------------------------------------------------------------- fixed rules

def _goal_distance_after(obs: Observation, d: str) -> int:
    dx, dy = DIRS[d]
    return abs(obs.goal_dx - dx) + abs(obs.goal_dy - dy)


def expert_policy(obs: Observation) -> str:
    """Greedy DFS: nearest-to-goal unexplored exit, otherwise backtrack."""
    if obs.unexplored:
        return min(obs.unexplored, key=lambda d: (_goal_distance_after(obs, d), ACTIONS.index(d)))
    if obs.way_back is not None:
        return obs.way_back
    return obs.open[0]  # start cell fully explored: nothing left, any move


_RIGHT = {"north": "east", "east": "south", "south": "west", "west": "north"}
_LEFT = {v: k for k, v in _RIGHT.items()}


def wall_follower_policy(obs: Observation) -> str:
    """Right-hand rule relative to the last heading."""
    heading = obs.heading or "north"
    for d in (_RIGHT[heading], heading, _LEFT[heading], OPPOSITE[heading]):
        if d in obs.open:
            return d
    return heading


@dataclass(frozen=True)
class RulePolicy:
    """Adapts a plain function Observation -> direction to the Policy interface."""

    rule: Callable[[Observation], str]

    def decide(self, obs: Observation) -> Decision:
        return Decision(self.rule(obs))


class RandomPolicy:
    def __init__(self, rng: random.Random):
        self.rng = rng

    def decide(self, obs: Observation) -> Decision:
        return Decision(self.rng.choice(obs.open))


class LookupPolicy:
    """Pure memorisation: the stored answer for this exact prompt, else what `fallback` says."""

    def __init__(self, table: dict[str, int], fallback: Policy):
        self.table = table
        self.fallback = fallback

    def decide(self, obs: Observation) -> Decision:
        k = self.table.get(render(obs))
        return self.fallback.decide(obs) if k is None else Decision(ACTIONS[k])


# ---------------------------------------------------------------- choosing one by name

def _brain(ckpt: Path, mask_walls: bool) -> Policy:
    from .brain import Brain  # torch import only when needed
    return Brain(ckpt, mask_walls=mask_walls)


@dataclass(frozen=True)
class PolicyEntry:
    label: Callable[[Path], str]             # shown on the panel
    build: Callable[[Path, bool], Policy]    # (checkpoint, mask_walls)


POLICIES: dict[str, PolicyEntry] = {
    "expert": PolicyEntry(lambda ckpt: "rule-based expert", lambda ckpt, mask: RulePolicy(expert_policy)),
    "wall": PolicyEntry(lambda ckpt: "right-hand wall follower", lambda ckpt, mask: RulePolicy(wall_follower_policy)),
    "brain": PolicyEntry(lambda ckpt: f"TinyStories-8M decision model ({ckpt.name})", _brain),
}
