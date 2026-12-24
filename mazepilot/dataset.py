"""Training, validation and test data: expert-labelled states from grid mazes.

Mazes have a random start and goal (half of them two random corners, the other
half any two cells). The behaviour policy follows the expert, but with
probability `eps` takes a random open direction instead, so the data covers
states the expert alone would never visit. Every visited state is labelled with
the expert's choice. Train, validation and test use disjoint maze seeds.

A fixed tenth of all prompts (`held_out`) is kept out of training as well, and
accuracy on those is reported separately.
"""

from __future__ import annotations

import random
import zlib

from .episode import step_limit
from .explorer import ACTIONS, Explorer, Observation
from .maze import Maze, generate, random_cells, random_corners
from .policies import expert_policy
from .prompt import render

SIZES = (4, 5, 6, 7, 8, 9, 10)
LOOPS = (0.0, 0.1, 0.2)
TRAIN_SEEDS = range(0, 6000)
VAL_SEEDS = range(50_000, 50_300)
TEST_SEEDS = range(90_000, 90_200)

Example = tuple[Observation, int]  # (observation, expert action index)


def maze_for(seed: int, layout: str = "random") -> Maze:
    """layout "random": random start and goal. "sw_ne": always south-west to north-east."""
    rng = random.Random(seed * 7919 + 1)
    w, h = rng.choice(SIZES), rng.choice(SIZES)
    loops = rng.choice(LOOPS)
    if layout == "sw_ne":
        return generate(w, h, seed, loops)
    start, goal = (random_corners if rng.random() < 0.5 else random_cells)(rng, w, h)
    return generate(w, h, seed, loops, start, goal)


def held_out(prompt: str) -> bool:
    return zlib.crc32(prompt.encode()) % 10 == 0


def collect(seeds: range, eps: float) -> list[Example]:
    """Labelled states of these mazes, one per distinct prompt."""
    out: dict[str, Example] = {}
    for seed in seeds:
        maze = maze_for(seed)
        rng = random.Random(seed)
        ex = Explorer(goal=maze.goal, cell=maze.start)
        for _ in range(step_limit(maze)):
            obs = ex.observe(maze.open_dirs(ex.cell))
            if obs.at_goal:
                break
            label = expert_policy(obs)
            out[render(obs)] = (obs, ACTIONS.index(label))
            ex.moved(rng.choice(obs.open) if rng.random() < eps else label)
    return list(out.values())


def training_examples(eps: float) -> list[Example]:
    return [(o, y) for o, y in collect(TRAIN_SEEDS, eps) if not held_out(render(o))]


def validation_examples(eps: float) -> list[Example]:
    return collect(VAL_SEEDS, eps)
