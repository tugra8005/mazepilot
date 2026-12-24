"""Grid episodes: fly a maze without Gazebo, one at a time or many in lockstep."""

from __future__ import annotations

import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .explorer import Explorer, Observation
from .maze import Cell, Maze
from .policies import BatchPolicy, Policy

OnStep = Callable[[Observation, str], None]


def step_limit(maze: Maze) -> int:
    return 4 * maze.width * maze.height


@dataclass
class EpisodeResult:
    success: bool
    steps: int
    optimal: int
    wall_hits: int
    path: list[Cell]


class GridEpisode:
    """One maze being flown. Ask for `next_observation`, answer with `apply`."""

    def __init__(self, maze: Maze, max_steps: int | None = None):
        self.maze = maze
        self.max_steps = max_steps or step_limit(maze)
        self.explorer = Explorer(goal=maze.goal, cell=maze.start)
        self.path = [maze.start]
        self.steps = 0
        self.wall_hits = 0

    def next_observation(self) -> Observation | None:
        """None when the episode is over: goal reached or out of steps."""
        ex = self.explorer
        if ex.cell == self.maze.goal or self.steps >= self.max_steps:
            return None
        return ex.observe(self.maze.open_dirs(ex.cell))

    def apply(self, action: str) -> None:
        self.steps += 1
        if not self.maze.is_open(self.explorer.cell, action):
            self.wall_hits += 1  # the safety layer refuses; drone stays put
            return
        self.explorer.moved(action)
        self.path.append(self.explorer.cell)

    def result(self) -> EpisodeResult:
        return EpisodeResult(
            success=self.explorer.cell == self.maze.goal,
            steps=self.steps,
            optimal=len(self.maze.shortest_path()) - 1,
            wall_hits=self.wall_hits,
            path=self.path,
        )


def run_episode(maze: Maze, policy: Policy, max_steps: int | None = None) -> EpisodeResult:
    episode = GridEpisode(maze, max_steps)
    while (obs := episode.next_observation()) is not None:
        episode.apply(policy.decide(obs).action)
    return episode.result()


def run_lockstep(mazes: Sequence[Maze], policy: BatchPolicy, on_step: OnStep | None = None) -> list[EpisodeResult]:
    """All mazes at once, so that each step is one batched decision."""
    episodes = [GridEpisode(m) for m in mazes]
    while True:
        active = [(e, obs) for e in episodes if (obs := e.next_observation()) is not None]
        if not active:
            return [e.result() for e in episodes]
        for (episode, obs), decision in zip(active, policy.decide_batch([obs for _, obs in active])):
            if on_step:
                on_step(obs, decision.action)
            episode.apply(decision.action)


def summarise(results: Sequence[EpisodeResult]) -> dict:
    solved = [r for r in results if r.success]
    return {
        "success_rate": round(len(solved) / len(results), 4),
        "moves_over_optimal": round(statistics.mean(r.steps / r.optimal for r in solved), 3) if solved else None,
        "wall_hits_per_episode": round(statistics.mean(r.wall_hits for r in results), 3),
    }
