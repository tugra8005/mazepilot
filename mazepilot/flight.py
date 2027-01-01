"""One flight: sense, decide, move, remember, until the goal or the step limit.

`Flight` depends on three interfaces and on nothing concrete, so it runs the same
with Gazebo (control.DroneLink) and with a simulated drone in the tests:

  Drone            the body: senses openings, flies to a neighbouring cell
  Policy           the decision maker (policies.py)
  FlightObserver   whoever wants to know what happens (observers.py)
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from .episode import step_limit
from .explorer import Explorer, Observation
from .maze import Cell, Maze, step
from .policies import Decision, Policy


class Position(Protocol):
    x: float
    y: float
    z: float


class Drone(Protocol):
    @property
    def state(self) -> Position: ...
    def current_cell(self) -> Cell: ...
    def open_dirs(self) -> list[str]: ...
    def takeoff(self) -> bool: ...
    def land(self) -> None: ...
    def fly_to_neighbour(self, direction: str) -> tuple[bool, str]: ...


@dataclass(frozen=True)
class FlightPlan:
    maze: Maze
    policy_name: str
    policy_label: str
    start: Cell
    optimal: int
    max_steps: int


@dataclass(frozen=True)
class Choice:
    """A decision that has been made but not flown yet."""

    step: int
    obs: Observation
    truth: list[str]      # what the maze file says is open; for logging only
    decision: Decision
    think_ms: float


@dataclass(frozen=True)
class Move:
    """What became of a choice."""

    choice: Choice
    moved: bool
    reason: str
    pose: tuple[float, float, float]


@dataclass(frozen=True)
class FlightSummary:
    policy: str
    reached_goal: bool
    moves: int
    optimal: int
    refusals: int
    perception_errors: int
    seconds: float


class FlightObserver:
    """Override what you need; every hook does nothing by default."""

    def on_start(self, plan: FlightPlan) -> None: ...
    def on_takeoff(self, ok: bool) -> None: ...
    def on_choice(self, choice: Choice) -> None: ...
    def on_drift(self, expected: Cell, actual: Cell) -> None: ...
    def on_move(self, move: Move) -> None: ...
    def on_arrival(self, obs: Observation) -> None: ...
    def on_end(self, summary: FlightSummary) -> None: ...


class Flight:
    def __init__(self, drone: Drone, policy: Policy, maze: Maze, policy_name: str = "", policy_label: str = "",
                 max_steps: int | None = None, observers: Sequence[FlightObserver] = ()):
        self.drone = drone
        self.policy = policy
        self.observers = observers
        self.plan = FlightPlan(maze, policy_name, policy_label, drone.current_cell(),
                               optimal=len(maze.shortest_path()) - 1, max_steps=max_steps or step_limit(maze))
        self.explorer = Explorer(goal=maze.goal, cell=self.plan.start)
        self.steps = self.refusals = self.perception_errors = 0

    def _tell(self, hook: str, *args) -> None:
        for o in self.observers:
            getattr(o, hook)(*args)

    def run(self) -> FlightSummary:
        self._tell("on_start", self.plan)
        self._tell("on_takeoff", self.drone.takeoff())
        t0 = time.monotonic()
        reached = self._fly_to_goal()
        seconds = round(time.monotonic() - t0, 1)
        self.drone.land()
        summary = FlightSummary(self.plan.policy_name, reached, self.steps, self.plan.optimal,
                                self.refusals, self.perception_errors, seconds)
        self._tell("on_end", summary)
        return summary

    def _fly_to_goal(self) -> bool:
        while self.steps < self.plan.max_steps:
            truth = self.plan.maze.open_dirs(self.explorer.cell)
            obs = self.explorer.observe(self.drone.open_dirs())
            if sorted(obs.open) != sorted(truth):
                self.perception_errors += 1
            if obs.at_goal:
                self._tell("on_arrival", obs)
                return True
            self._execute(self._choose(obs, truth))
        return False

    def _choose(self, obs: Observation, truth: list[str]) -> Choice:
        t0 = time.monotonic()
        decision = self.policy.decide(obs)
        think_ms = round((time.monotonic() - t0) * 1000, 1)
        choice = Choice(self.steps + 1, obs, truth, decision, think_ms)
        self._tell("on_choice", choice)
        return choice

    def _execute(self, choice: Choice) -> None:
        ex, action = self.explorer, choice.decision.action
        moved, reason = self.drone.fly_to_neighbour(action)
        self.steps += 1
        actual = self.drone.current_cell()
        if not moved and actual == step(ex.cell, action):
            # aborted after crossing into the next cell: the drone re-centred there, so the
            # memory has to follow or every later observation describes the wrong cell
            moved = True
        if moved:
            ex.moved(action)
            if actual != ex.cell:
                self._tell("on_drift", ex.cell, actual)
        else:
            self.refusals += 1
        s = self.drone.state
        self._tell("on_move", Move(choice, moved, reason, (round(s.x, 2), round(s.y, 2), round(s.z, 2))))
