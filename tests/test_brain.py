import pytest

from mazepilot.explorer import Explorer
from mazepilot.maze import generate
from mazepilot.policies import expert_policy
from mazepilot.prompt import render


def _obs_after(moves):
    m = generate(6, 6, seed=0, loops=0.15)
    ex = Explorer(goal=m.goal, cell=m.start)
    for d in moves:
        ex.moved(d)
    return ex.observe(m.open_dirs(ex.cell))


def test_prompt_describes_every_side_and_goal():
    obs = _obs_after(["east"])
    text = render(obs)
    for d in ("north", "east", "south", "west"):
        assert f"To the {d} " in text
    assert "To the west is the way back." in text
    assert "4 steps east and 5 steps north" in text
    assert text.endswith("The drone flies")


def test_prompt_at_start_has_no_way_back():
    assert "way back" not in render(_obs_after([]))


@pytest.fixture(scope="module")
def base_brain():
    transformers = pytest.importorskip("transformers")  # noqa: F841
    from mazepilot.brain import BASE_MODEL, Brain
    try:
        return Brain(BASE_MODEL)
    except OSError:
        pytest.skip("TinyStories-8M not downloaded")


def test_probabilities_are_typed_and_masked(base_brain):
    obs = _obs_after(["east"])
    decision = base_brain.decide(obs)
    action, probs = decision.action, decision.probs
    assert set(probs) == {"north", "east", "south", "west"}
    assert abs(sum(probs.values()) - 1) < 1e-3
    for d in probs:
        if d not in obs.open:
            assert probs[d] == 0
    assert action in obs.open
    assert expert_policy(obs) in obs.open
