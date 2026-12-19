import pytest
import torch

from specdecode.demo import compare, tiny
from specdecode.exhaustive import CASES, enumerate_case
from specdecode.policy import Controller


@pytest.mark.parametrize("cap", [1, 2, 15])
def test_online_parity(cap):
    models, ids, eos = tiny()
    result = compare(models, torch.tensor([ids]), cap, eos, False, 1)
    assert result["parity"] and len(result["output"]) == cap


@pytest.mark.parametrize("case", CASES)
def test_joint_distribution(case):
    for assisted in (False, True):
        assert enumerate_case(case, assisted)["exact_tv"] == "0"


def test_conditional_trials_stop_after_rejection():
    c = Controller({"16": {"p": [0.75] * 8}}, 16, "adaptive")
    c.update(4, 1)
    assert c.hit == [1.0] + [0.0] * 7
    assert c.seen == [1.0, 1.0] + [0.0] * 6
    c.update(0, 0)
    assert c.seen[:2] == [0.6, 0.6]
    with pytest.raises(ValueError):
        c.update(2, 3)


def test_reentry_cost_can_reverse_decision():
    t = dict(T1=10.0, T3=11.0, D1=4.0, D5=20.0, p=[0.85] * 8)
    costs = {"16": t}
    assert Controller(costs, 16, "no_switch").choose(4, 3, False, False) == 2
    assert Controller(costs, 16, "adaptive").choose(4, 3, False, False) == 0


def test_demo_cli(monkeypatch, capsys):
    import json
    from specdecode.demo import main

    monkeypatch.setattr("sys.argv", ["demo", "--repeats", "1", "--cap", "4"])
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["parity"] and result["cached_sample_trace_matches"]

    trace = result["adaptive_trace"]
    assert trace["proposed"] == sum(result["adaptive_actions"])
    assert 0 <= trace["accepted"] <= trace["proposed"]
    assert result["target_over_method"]["target"] == 1.0
