"""Observation -> short plain-English text for a TinyStories-sized model.

The wording sticks to simple words because the base model only ever saw
children's stories. The answer is the next token: " north", " east",
" south" or " west" (each a single GPT-Neo token).
"""

from __future__ import annotations

from .explorer import ACTIONS, Observation


def _steps(n: int, pos: str, neg: str) -> str:
    if n == 0:
        return ""
    word = pos if n > 0 else neg
    k = abs(n)
    return f"{k} step{'s' if k > 1 else ''} {word}"


def _side(obs: Observation, d: str) -> str:
    if d not in obs.open:
        return "there is a wall"
    if d == obs.way_back:
        return "is the way back"
    if d in obs.unexplored:
        return "the path is new"
    return "the path was seen before"


def render(obs: Observation) -> str:
    parts = [p for p in (_steps(obs.goal_dx, "east", "west"), _steps(obs.goal_dy, "north", "south")) if p]
    goal = " and ".join(parts) if parts else "here"
    lines = [f"A small drone is in a maze. The goal is {goal}."]
    lines += [f"To the {d} {_side(obs, d)}." for d in ACTIONS]
    times = "1 time" if obs.visits_here == 1 else f"{obs.visits_here} times"
    lines.append(f"The drone has been here {times}. The drone flies")
    return " ".join(lines)
