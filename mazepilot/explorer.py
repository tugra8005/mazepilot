"""What the drone knows while exploring, kept as a memory of visited cells.

The decision maker (expert, wall-follower or LLM) only ever sees an
`Observation`: which compass directions are open at the current cell, whether
each leads somewhere already visited, which one is the way back, and where the
goal is relative to the drone. It never sees the full maze.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .maze import DIRS, Cell, step

ACTIONS = tuple(DIRS)  # ("north", "east", "south", "west")


@dataclass(frozen=True)
class Observation:
    cell: Cell
    open: tuple[str, ...]            # open directions at this cell
    unexplored: tuple[str, ...]      # open and leading to a never-visited cell
    way_back: str | None             # direction toward the cell we came from (DFS parent)
    goal_dx: int                     # cells east (+) / west (-) to the goal
    goal_dy: int                     # cells north (+) / south (-) to the goal
    visits_here: int
    heading: str | None              # direction of the last move
    at_goal: bool


@dataclass
class Explorer:
    """Online DFS memory. Fed by sensed openings, not by the maze itself."""

    goal: Cell
    cell: Cell
    visits: dict[Cell, int] = field(default_factory=dict)
    parent: dict[Cell, Cell | None] = field(default_factory=dict)
    heading: str | None = None

    def __post_init__(self) -> None:
        self.visits[self.cell] = 1
        self.parent[self.cell] = None

    def observe(self, open_dirs: list[str]) -> Observation:
        unexplored = tuple(d for d in open_dirs if step(self.cell, d) not in self.visits)
        par = self.parent.get(self.cell)
        way_back = None
        if par is not None:
            way_back = next(d for d in DIRS if step(self.cell, d) == par)
        return Observation(
            cell=self.cell,
            open=tuple(open_dirs),
            unexplored=unexplored,
            way_back=way_back,
            goal_dx=self.goal[0] - self.cell[0],
            goal_dy=self.goal[1] - self.cell[1],
            visits_here=self.visits[self.cell],
            heading=self.heading,
            at_goal=self.cell == self.goal,
        )

    def moved(self, direction: str) -> None:
        nxt = step(self.cell, direction)
        if nxt not in self.visits:
            self.parent[nxt] = self.cell
        self.visits[nxt] = self.visits.get(nxt, 0) + 1
        self.cell = nxt
        self.heading = direction
