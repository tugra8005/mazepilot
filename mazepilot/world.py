"""Maze worlds on disk: write the .sdf with a .json next to it, read the .json back, command line.

  python -m mazepilot.world --random
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from .maze import Maze, generate, random_corners
from .paths import DEFAULT_WORLD
from .sdf import world_sdf


def write_world(maze: Maze, path: Path, cell_size: float = 2.0, meta: dict | None = None) -> Path:
    """Write the .sdf and a .json next to it (the runner reads cell size, start and goal from it)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(world_sdf(maze, cell_size))
    info = {
        "width": maze.width,
        "height": maze.height,
        "start": list(maze.start),
        "goal": list(maze.goal),
        "cell_size": cell_size,
        "openings": {f"{x},{y}": sorted(d) for (x, y), d in maze.openings.items()},
        **(meta or {}),
    }
    path.with_suffix(".json").write_text(json.dumps(info, indent=1))
    return path


def load_maze(json_path: Path) -> tuple[Maze, float]:
    info = json.loads(json_path.read_text())
    maze = Maze(info["width"], info["height"], tuple(info["start"]), tuple(info["goal"]))
    for key, dirs in info["openings"].items():
        x, y = map(int, key.split(","))
        maze.openings[(x, y)] = set(dirs)
    return maze, float(info["cell_size"])


def random_params(seed: int) -> dict:
    """Size, loop density, start and goal derived from the seed, so the seed alone reproduces the maze."""
    rng = random.Random(seed)
    width, height, loops = rng.randint(5, 9), rng.randint(5, 9), round(rng.uniform(0.0, 0.3), 2)
    start, goal = random_corners(rng, width, height)
    return {"width": width, "height": height, "loops": loops, "start": start, "goal": goal}


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate a maze world for Gazebo")
    ap.add_argument("--random", action="store_true",
                    help="new random maze: random seed (unless --seed), size 5-9 x 5-9, loop density 0-0.3, "
                         "start and goal in random corners")
    ap.add_argument("--width", type=int, default=6)
    ap.add_argument("--height", type=int, default=6)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--loops", type=float, default=0.15)
    ap.add_argument("--start", default=None, help="start cell x,y (default: 0,0, or a random corner with --random)")
    ap.add_argument("--goal", default=None, help="goal cell x,y (default: far corner, or a random corner with --random)")
    ap.add_argument("--out", type=Path, default=DEFAULT_WORLD)
    a = ap.parse_args()
    if a.random:
        # 100000-999999: outside the train (0-2999), validation (50000-) and test (90000-) seeds
        seed = a.seed if a.seed is not None else random.SystemRandom().randint(100_000, 999_999)
        p = random_params(seed)
        width, height, loops, start, goal = p["width"], p["height"], p["loops"], p["start"], p["goal"]
    else:
        seed = a.seed if a.seed is not None else 0
        width, height, loops, start, goal = a.width, a.height, a.loops, (0, 0), None
    cell = lambda t: tuple(int(v) for v in t.split(","))
    maze = generate(width, height, seed, loops, cell(a.start) if a.start else start, cell(a.goal) if a.goal else goal)
    write_world(maze, a.out, meta={"seed": seed, "loops": loops})
    print(maze.ascii())
    print(f"maze {width}x{height}, seed {seed}, loops {loops}, start {maze.start}, goal {maze.goal}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
