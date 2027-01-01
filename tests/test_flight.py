import json

from simulated_drone import SimulatedDrone

from mazepilot.episode import run_episode
from mazepilot.flight import Flight, FlightObserver
from mazepilot.maze import generate
from mazepilot.observers import JsonlLog, PanelObserver
from mazepilot.policies import RulePolicy, expert_policy

EXPERT = RulePolicy(expert_policy)
MAZE = generate(7, 6, seed=5, loops=0.15, start=(6, 0), goal=(0, 5))


class Recorder(FlightObserver):
    def __init__(self):
        self.moves = []
        self.drifts = []

    def on_move(self, move):
        self.moves.append(move)

    def on_drift(self, expected, actual):
        self.drifts.append((expected, actual))


def test_flight_makes_the_same_moves_as_the_grid_episode():
    drone = SimulatedDrone(MAZE)
    summary = Flight(drone, EXPERT, MAZE).run()
    assert summary.reached_goal and drone.landed
    assert summary.moves == run_episode(MAZE, EXPERT).steps
    assert summary.refusals == summary.perception_errors == 0


def test_move_aborted_before_leaving_is_retried():
    clean = Flight(SimulatedDrone(MAZE), EXPERT, MAZE).run()
    summary = Flight(SimulatedDrone(MAZE, abort_before=(3,)), EXPERT, MAZE).run()
    assert summary.reached_goal
    assert summary.refusals == 1
    assert summary.moves == clean.moves + 1


def test_memory_follows_a_move_aborted_after_crossing():
    clean = Flight(SimulatedDrone(MAZE), EXPERT, MAZE).run()
    seen = Recorder()
    summary = Flight(SimulatedDrone(MAZE, abort_after=(2, 4)), EXPERT, MAZE, observers=[seen]).run()
    assert summary.reached_goal
    assert summary.moves == clean.moves
    assert summary.refusals == summary.perception_errors == 0
    assert seen.drifts == []


def test_safety_layer_refusal_keeps_the_drone_in_place():
    wall = next(d for d in ("north", "east", "south", "west") if d not in MAZE.open_dirs(MAZE.start))
    drone = SimulatedDrone(MAZE)
    summary = Flight(drone, RulePolicy(lambda obs: wall), MAZE, max_steps=5).run()
    assert not summary.reached_goal
    assert summary.moves == summary.refusals == 5
    assert drone.cell == MAZE.start and drone.landed


def test_log_has_one_line_per_move_and_a_summary(tmp_path):
    log = JsonlLog(tmp_path / "runs" / "x.jsonl")
    summary = Flight(SimulatedDrone(MAZE), EXPERT, MAZE, "expert", observers=[log]).run()
    *moves, last = [json.loads(line) for line in log.path.read_text().splitlines()]
    assert len(moves) == summary.moves
    assert last["summary"] and last["reached_goal"] and last["policy"] == "expert"


def test_panel_events_arrive_in_order():
    events = []
    Flight(SimulatedDrone(MAZE), EXPERT, MAZE, observers=[PanelObserver(events.append)]).run()
    kinds = [e["type"] for e in events]
    assert kinds[0] == "init" and kinds[-2:] == ["arrived", "summary"]
    assert kinds[1:-2] == ["decision", "result"] * ((len(kinds) - 3) // 2)
    json.dumps(events)
