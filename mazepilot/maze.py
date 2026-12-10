"""Grid maze: generation, neighbour queries and Gazebo SDF export.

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
    """Recursive backtracker (perfect maze). `loops` > 0 knocks out extra walls to add cycles.

    Start and goal only choose which cells are marked; the carving is seeded the same way.
    Default: start south-west corner, goal north-east corner (the training distribution).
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


# ---------------------------------------------------------------- SDF export

def _wall_segments(maze: Maze) -> list[tuple[float, float, float, float]]:
    """Wall segments as (x0, y0, x1, y1) in cell units, merged along straight runs."""
    horiz: list[tuple[int, int, int]] = []  # (y_line, x_from, x_to)
    vert: list[tuple[int, int, int]] = []   # (x_line, y_from, y_to)
    for y_line in range(maze.height + 1):
        run = None
        for x in range(maze.width + 1):
            closed = False
            if x < maze.width:
                below, above = (x, y_line - 1), (x, y_line)
                closed = not (maze.inside(below) and maze.is_open(below, "north"))
                if not maze.inside(below) and not maze.inside(above):
                    closed = False
            if closed and run is None:
                run = x
            elif not closed and run is not None:
                horiz.append((y_line, run, x))
                run = None
    for x_line in range(maze.width + 1):
        run = None
        for y in range(maze.height + 1):
            closed = False
            if y < maze.height:
                left = (x_line - 1, y)
                closed = not (maze.inside(left) and maze.is_open(left, "east"))
            if closed and run is None:
                run = y
            elif not closed and run is not None:
                vert.append((x_line, run, y))
                run = None
    segs = [(float(a), float(yl), float(b), float(yl)) for yl, a, b in horiz]
    segs += [(float(xl), float(a), float(xl), float(b)) for xl, a, b in vert]
    return segs


def to_sdf_model(maze: Maze, cell_size: float = 2.0, wall_height: float = 2.5, thickness: float = 0.12) -> str:
    links = []
    for i, (x0, y0, x1, y1) in enumerate(_wall_segments(maze)):
        cx, cy = (x0 + x1) / 2 * cell_size, (y0 + y1) / 2 * cell_size
        if y0 == y1:
            sx, sy = (x1 - x0) * cell_size + thickness, thickness
        else:
            sx, sy = thickness, (y1 - y0) * cell_size + thickness
        geom = f"<geometry><box><size>{sx:.3f} {sy:.3f} {wall_height}</size></box></geometry>"
        links.append(
            f"""      <link name="wall_{i}">
        <pose>{cx:.3f} {cy:.3f} {wall_height / 2} 0 0 0</pose>
        <collision name="c">{geom}</collision>
        <visual name="v">{geom}
          <material><ambient>0.55 0.52 0.48 1</ambient><diffuse>0.7 0.66 0.6 1</diffuse></material>
        </visual>
      </link>"""
        )
    gx, gy = ((maze.goal[0] + 0.5) * cell_size, (maze.goal[1] + 0.5) * cell_size)
    links.append(
        f"""      <link name="goal_marker">
        <pose>{gx:.3f} {gy:.3f} 0.01 0 0 0</pose>
        <visual name="v">
          <geometry><cylinder><radius>{cell_size * 0.35:.3f}</radius><length>0.02</length></cylinder></geometry>
          <material><ambient>0.1 0.8 0.2 1</ambient><diffuse>0.1 0.8 0.2 1</diffuse><emissive>0.05 0.4 0.1 1</emissive></material>
        </visual>
      </link>"""
    )
    return '    <model name="maze">\n      <static>true</static>\n' + "\n".join(links) + "\n    </model>"
