"""A drone that flies the maze in memory: flight.Drone without Gazebo.

`abort_before` / `abort_after` are the numbers of the flights to a neighbour
(1 = first) that fail before leaving, or after entering, the next cell.
"""

from types import SimpleNamespace

from mazepilot.maze import Maze, step


class SimulatedDrone:
    def __init__(self, maze: Maze, abort_before=(), abort_after=()):
        self.maze = maze
        self.cell = maze.start
        self.abort_before = abort_before
        self.abort_after = abort_after
        self.flights = 0
        self.landed = False

    @property
    def state(self):
        return SimpleNamespace(x=float(self.cell[0]), y=float(self.cell[1]), z=1.2)

    def current_cell(self):
        return self.cell

    def open_dirs(self):
        return self.maze.open_dirs(self.cell)

    def takeoff(self):
        return True

    def land(self):
        self.landed = True

    def fly_to_neighbour(self, direction):
        self.flights += 1
        if not self.maze.is_open(self.cell, direction):
            return False, "refused"
        if self.flights in self.abort_before:
            return False, "aborted"
        self.cell = step(self.cell, direction)
        if self.flights in self.abort_after:
            return False, "aborted"
        return True, "ok"
