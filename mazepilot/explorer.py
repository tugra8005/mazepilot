"""What the drone knows while exploring, plus the baseline policies.

The decision maker (expert, wall-follower or LLM) only ever sees an
`Observation`: which compass directions are open at the current cell, whether
each leads somewhere already visited, which one is the way back, and where the
goal is relative to the drone. It never sees the full maze.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

from .maze import DIRS, OPPOSITE, Cell, Maze, step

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


# ---------------------------------------------------------------- policies

class Policy(Protocol):
    def __call__(self, obs: Observation) -> str: ...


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


# ---------------------------------------------------------------- grid episodes

@dataclass
class EpisodeResult:
    success: bool
    steps: int
    optimal: int
    wall_hits: int
    path: list[Cell]


def run_grid_episode(
    maze: Maze,
    policy: Callable[[Observation], str],
    max_steps: int | None = None,
    on_step: Callable[[Observation, str], None] | None = None,
) -> EpisodeResult:
    max_steps = max_steps or 4 * maze.width * maze.height
    ex = Explorer(goal=maze.goal, cell=maze.start)
    path = [ex.cell]
    hits = 0
    steps = 0
    while steps < max_steps:
        obs = ex.observe(maze.open_dirs(ex.cell))
        if obs.at_goal:
            break
        action = policy(obs)
        if on_step:
            on_step(obs, action)
        steps += 1
        if action not in obs.open:
            hits += 1  # the safety layer refuses; drone stays put
            continue
        ex.moved(action)
        path.append(ex.cell)
    return EpisodeResult(
        success=ex.cell == maze.goal,
        steps=steps,
        optimal=len(maze.shortest_path()) - 1,
        wall_hits=hits,
        path=path,
    )
