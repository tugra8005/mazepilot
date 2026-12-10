from mazepilot.explorer import expert_policy, run_grid_episode, wall_follower_policy
from mazepilot.maze import _wall_segments, generate, to_sdf_model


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
            r = run_grid_episode(m, expert_policy)
            assert r.success and r.wall_hits == 0, seed


def test_wall_follower_solves_perfect_mazes():
    for seed in range(50):
        r = run_grid_episode(generate(9, 9, seed), wall_follower_policy)
        assert r.success and r.wall_hits == 0, seed


def test_wall_segments_cover_boundary():
    m = generate(4, 3, seed=0)
    segs = _wall_segments(m)
    # outer boundary: bottom and left walls are single merged runs
    assert (0.0, 0.0, 4.0, 0.0) in segs
    assert (0.0, 0.0, 0.0, 3.0) in segs
    assert "goal_marker" in to_sdf_model(m)
