"""Named sets of test mazes. To add one, write a function and decorate it with @scenario.

Every scenario uses seeds outside the training data; some also use loop
densities, sizes or goal offsets that training never had.
"""

from __future__ import annotations

import random
from collections.abc import Callable

from .maze import Maze, generate, random_cells, random_corners
from .world import random_params

MazeBuilder = Callable[[random.Random, int, int, int], Maze]  # (rng, width, height, seed)

FIRST_SEED = 700_000
SCENARIOS: dict[str, MazeBuilder] = {}


def scenario(name: str) -> Callable[[MazeBuilder], MazeBuilder]:
    def register(build: MazeBuilder) -> MazeBuilder:
        SCENARIOS[name] = build
        return build
    return register


@scenario("unseen_seeds_loops_0.3")
def _more_loops(rng, w, h, seed):
    return generate(w, h, seed, 0.3)


@scenario("goal_sw_start_ne")
def _reversed(rng, w, h, seed):
    return generate(w, h, seed, 0.15, start=(w - 1, h - 1), goal=(0, 0))


@scenario("random_corners")
def _random_corners(rng, w, h, seed):
    return generate(w, h, seed, 0.15, *random_corners(rng, w, h))


@scenario("random_cells")
def _random_cells(rng, w, h, seed):
    return generate(w, h, seed, 0.15, *random_cells(rng, w, h))


@scenario("demo_mazes")
def _demo(rng, w, h, seed):
    """What scripts/run.sh generates."""
    return generate(seed=seed, **random_params(seed))


@scenario("big_14x14")
def _big(rng, w, h, seed):
    return generate(14, 14, seed, 0.15)


@scenario("big_14x14_random_corners")
def _big_random_corners(rng, w, h, seed):
    return generate(14, 14, seed, 0.15, *random_corners(rng, 14, 14))


def scenario_mazes(name: str, count: int) -> list[Maze]:
    mazes = []
    for seed in range(FIRST_SEED, FIRST_SEED + count):
        rng = random.Random(seed)
        w, h = rng.randint(4, 10), rng.randint(4, 10)
        mazes.append(SCENARIOS[name](rng, w, h, seed))
    return mazes
