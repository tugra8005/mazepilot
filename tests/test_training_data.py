from mazepilot.dataset import collect, held_out, maze_for
from mazepilot.explorer import ACTIONS
from mazepilot.policies import expert_policy
from mazepilot.prompt import render


def test_training_mazes_cover_every_goal_direction():
    signs = set()
    for seed in range(300):
        m = maze_for(seed)
        dx, dy = m.goal[0] - m.start[0], m.goal[1] - m.start[1]
        signs.add(((dx > 0) - (dx < 0), (dy > 0) - (dy < 0)))
    assert len(signs) == 8  # every direction except "already there"


def test_old_layout_is_still_available():
    m = maze_for(90_000, "sw_ne")
    assert m.start == (0, 0) and m.goal == (m.width - 1, m.height - 1)


def test_labels_are_the_expert_choice_and_held_out_share_is_a_tenth():
    data = collect(range(60), eps=0.2)
    assert all(ACTIONS[y] == expert_policy(o) for o, y in data)
    share = sum(held_out(render(o)) for o, _ in data) / len(data)
    assert 0.07 < share < 0.13
