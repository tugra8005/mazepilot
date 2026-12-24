"""Grid maze: generation and neighbour queries. Knows nothing about Gazebo (see sdf.py).

Coordinates: cell (x, y), x grows east, y grows north. In the Gazebo world a
cell's centre is at ((x + 0.5) * cell_size, (y + 0.5) * cell_size).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

DIRS: dict[str, tuple[int, int]] = {"north": (0, 1), "east": (1, 0), "south": (0, -1), "west": (-1, 0)}
OPPOSITE = {"north": "south", "south": "north", "east": "west", "west": "east"}

Cell = tuple[int, int]


def step(cell: Cell, direction: str) -> Cell:
    dx, dy = DIRS[direction]
    return (cell[0] + dx, cell[1] + dy)


@dataclass
class Maze:
    width: int
    height: int
    start: Cell = (0, 0)
    goal: Cell = (-1, -1)  # (-1, -1) means: far corner
    # open passages per cell: openings[(x, y)] = {"north", "east", ...}
    openings: dict[Cell, set[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.goal == (-1, -1):
            self.goal = (self.width - 1, self.height - 1)
        for x in range(self.width):
            for y in range(self.height):
                self.openings.setdefault((x, y), set())

    def inside(self, cell: Cell) -> bool:
        return 0 <= cell[0] < self.width and 0 <= cell[1] < self.height

    def is_open(self, cell: Cell, direction: str) -> bool:
        return direction in self.openings[cell]

    def carve(self, cell: Cell, direction: str) -> None:
        other = step(cell, direction)
        assert self.inside(other), (cell, direction)
        self.openings[cell].add(direction)
        self.openings[other].add(OPPOSITE[direction])

    def open_dirs(self, cell: Cell) -> list[str]:
        return [d for d in DIRS if d in self.openings[cell]]

    def shortest_path(self, src: Cell | None = None, dst: Cell | None = None) -> list[Cell]:
        """BFS path from src to dst (inclusive). Used for scoring, never shown to the model."""
        src = self.start if src is None else src
        dst = self.goal if dst is None else dst
        prev: dict[Cell, Cell | None] = {src: None}
        queue = [src]
        for cur in queue:
            if cur == dst:
                break
            for d in self.open_dirs(cur):
                nxt = step(cur, d)
                if nxt not in prev:
                    prev[nxt] = cur
                    queue.append(nxt)
        path: list[Cell] = []
        node: Cell | None = dst
        while node is not None:
            path.append(node)
            node = prev[node]
        return path[::-1]

    def ascii(self, marks: dict[Cell, str] | None = None) -> str:
        marks = marks or {}
        rows = ["+" + "---+" * self.width]
        for y in reversed(range(self.height)):
            line, floor = "|", "+"
            for x in range(self.width):
                c = (x, y)
                ch = marks.get(c, "S" if c == self.start else "G" if c == self.goal else " ")
                line += f" {ch} " + (" " if self.is_open(c, "east") else "|")
                floor += ("   " if self.is_open(c, "south") else "---") + "+"
            rows += [line, floor]
        return "\n".join(rows)


def generate(width: int, height: int, seed: int, loops: float = 0.0,
             start: Cell = (0, 0), goal: Cell | None = None) -> Maze:
    """Recursive backtracker (perfect maze), carved from `start`.

    `loops` > 0 knocks out extra walls to add cycles.
    Default: start south-west corner, goal north-east corner.
    """
    rng = random.Random(seed)
    maze = Maze(width, height, start, goal if goal is not None else (width - 1, height - 1))
    stack = [maze.start]
    seen = {maze.start}
    while stack:
        cur = stack[-1]
        choices = [d for d in DIRS if maze.inside(step(cur, d)) and step(cur, d) not in seen]
        if not choices:
            stack.pop()
            continue
        d = rng.choice(choices)
        maze.carve(cur, d)
        nxt = step(cur, d)
        seen.add(nxt)
        stack.append(nxt)
    if loops > 0:
        candidates = [
            (c, d)
            for c in maze.openings
            for d in ("north", "east")
            if maze.inside(step(c, d)) and not maze.is_open(c, d)
        ]
        for c, d in rng.sample(candidates, int(len(candidates) * loops)):
            maze.carve(c, d)
    return maze


def random_corners(rng: random.Random, width: int, height: int) -> tuple[Cell, Cell]:
    """Two different corners as (start, goal)."""
    start, goal = rng.sample([(0, 0), (width - 1, 0), (0, height - 1), (width - 1, height - 1)], 2)
    return start, goal


def random_cells(rng: random.Random, width: int, height: int) -> tuple[Cell, Cell]:
    """Any two different cells as (start, goal)."""
    start, goal = rng.sample([(x, y) for x in range(width) for y in range(height)], 2)
    return start, goal
