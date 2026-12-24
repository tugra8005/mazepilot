import random

from mazepilot.episode import run_episode, run_lockstep, summarise
from mazepilot.maze import generate
from mazepilot.policies import POLICIES, LookupPolicy, RandomPolicy, RulePolicy, expert_policy
from mazepilot.prompt import render
from mazepilot.scenarios import SCENARIOS, scenario_mazes


class BatchExpert(RulePolicy):
    def decide_batch(self, observations):
        return [self.decide(o) for o in observations]


def test_lockstep_gives_the_same_episodes_as_one_by_one():
    mazes = [generate(6, 5, seed, 0.1) for seed in range(20)]
    policy = BatchExpert(expert_policy)
    assert run_lockstep(mazes, policy) == [run_episode(m, policy) for m in mazes]


def test_lookup_answers_from_the_table_and_falls_back_otherwise():
    from mazepilot.explorer import Explorer
    m = generate(5, 5, seed=1)
    obs = Explorer(goal=m.goal, cell=m.start).observe(m.open_dirs(m.start))
    fallback = RulePolicy(lambda o: "fallback")
    assert LookupPolicy({render(obs): 2}, fallback).decide(obs).action == "south"
    assert LookupPolicy({}, fallback).decide(obs).action == "fallback"


def test_random_policy_never_hits_a_wall():
    r = run_episode(generate(5, 5, seed=2), RandomPolicy(random.Random(0)))
    assert r.wall_hits == 0


def test_every_scenario_is_solvable_and_reproducible():
    for name in SCENARIOS:
        mazes = scenario_mazes(name, 5)
        assert mazes == scenario_mazes(name, 5)
        assert summarise([run_episode(m, RulePolicy(expert_policy)) for m in mazes])["success_rate"] == 1


def test_rule_policies_are_registered(tmp_path):
    assert set(POLICIES) == {"expert", "wall", "brain"}
    assert POLICIES["expert"].build(tmp_path, True).decide
    assert "brain-8m" in POLICIES["brain"].label(tmp_path / "brain-8m")
