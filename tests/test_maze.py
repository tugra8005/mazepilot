import random

import pytest

from mazepilot.episode import run_episode
from mazepilot.maze import generate, random_cells, random_corners
from mazepilot.policies import RulePolicy, expert_policy, wall_follower_policy
from mazepilot.sdf import _wall_segments, to_sdf_model
from mazepilot.world import random_params


def test_perfect_maze_is_connected_tree():
    m = generate(8, 6, seed=1)
    edges = sum(len(v) for v in m.openings.values()) // 2
    assert edges == 8 * 6 - 1
    assert m.shortest_path()[-1] == m.goal


def test_generation_is_deterministic():
    assert generate(7, 7, seed=3).openings == generate(7, 7, seed=3).openings


def test_expert_always_solves():
    for seed in range(50):
        for loops in (0.0, 0.15):
            m = generate(9, 9, seed, loops)
            r = run_episode(m, RulePolicy(expert_policy))
            assert r.success and r.wall_hits == 0, seed


def test_wall_follower_solves_perfect_mazes():
    for seed in range(50):
        r = run_episode(generate(9, 9, seed), RulePolicy(wall_follower_policy))
        assert r.success and r.wall_hits == 0, seed


def test_wall_segments_cover_boundary():
    m = generate(4, 3, seed=0)
    segs = _wall_segments(m)
    # outer boundary: bottom and left walls are single merged runs
    assert (0.0, 0.0, 4.0, 0.0) in segs
    assert (0.0, 0.0, 0.0, 3.0) in segs
    assert "goal_marker" in to_sdf_model(m)


@pytest.mark.parametrize("pick", [random_corners, random_cells])
def test_expert_solves_any_start_and_goal(pick):
    for seed in range(100):
        start, goal = pick(random.Random(seed), 7, 6)
        assert start != goal
        r = run_episode(generate(7, 6, seed, 0.15, start, goal), RulePolicy(expert_policy))
        assert r.success and r.wall_hits == 0, seed


def test_demo_mazes_are_reproducible_and_use_every_corner_pair():
    pairs = set()
    for seed in range(100_000, 100_200):
        p = random_params(seed)
        assert p == random_params(seed)
        w, h = p["width"], p["height"]
        pairs.add(tuple((x > 0, y > 0) for x, y in (p["start"], p["goal"])))
        assert all(x in (0, w - 1) and y in (0, h - 1) for x, y in (p["start"], p["goal"]))
    assert len(pairs) == 12
