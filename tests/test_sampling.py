from types import SimpleNamespace

import pytest
import torch

from specdecode.sampling import Round, _accept, _residual, sample


class TableModel:
    """A prefix-dependent causal model. Each cache key stores the actual token ID."""

    def __init__(self, rule, vocab=5):
        self.rule = rule
        self.config = SimpleNamespace(vocab_size=vocab)
        self.device = torch.device("cpu")
        self.training = False
        self.calls = []

    def __call__(
        self,
        *,
        input_ids,
        use_cache,
        logits_to_keep,
        return_dict,
        past_key_values=None,
        cache_position=None,
    ):
        query = tuple(input_ids[0].tolist())
        assert return_dict and input_ids.shape[0] == 1
        assert use_cache == (past_key_values is not None)
        history = ()
        if use_cache:
            length = past_key_values.get_seq_length()
            assert cache_position.tolist() == list(range(length, length + len(query)))
            if length:
                history = tuple(past_key_values[0][0].flatten().tolist())
            keys = input_ids.reshape(1, 1, -1, 1)
            past_key_values.update(keys, keys, 0)
        self.calls.append((history, query))
        full = history + query
        assert 1 <= logits_to_keep <= len(query)
        rows = []
        for end in range(len(full) - logits_to_keep + 1, len(full) + 1):
            prediction = self.rule(full[:end])
            if isinstance(prediction, int):
                prediction = [float(i == prediction) for i in range(self.config.vocab_size)]
            rows.append(prediction)
        return SimpleNamespace(logits=torch.tensor([rows]).log(), past_key_values=past_key_values)


def constant(token):
    return TableModel(lambda prefix: token)


def test_target_only_eos_and_prompt_is_unchanged():
    prompt = [4, 0]
    model = TableModel(lambda prefix: len(prefix))
    result = sample(model, prompt, max_new_tokens=5, eos_token_id=[3, 4])
    assert result.token_ids == (2, 3) and result.stop_reason == "eos"
    assert prompt == [4, 0]
    assert model.calls == [((), (4, 0)), ((), (4, 0, 2))]


def test_one_verification_per_block_with_bonus_and_truncated_tail():
    target = TableModel(lambda prefix: len(prefix) % 5)
    draft = TableModel(target.rule)
    result = sample(target, [0], draft=draft, k=2, max_new_tokens=4)
    assert result.rounds == (Round((1, 2), 2, (1, 2, 3), "bonus"), Round((4,), 1, (4,), "draft"))
    assert target.calls == [((), (0, 1, 2)), ((), (0, 1, 2, 3, 4))]
    assert result.stop_reason == "length"


@pytest.mark.parametrize("position", [0, 1, 2])
def test_first_rejection_removes_entire_suffix(position):
    target = TableModel(lambda prefix: 2 if len(prefix) == position + 1 else 1)
    result = sample(target, [0], draft=constant(1), k=3, max_new_tokens=5)
    assert result.rounds[0] == Round((1, 1, 1), position, (1,) * position + (2,), "correction")
    assert result.token_ids == (1,) * position + (2,) + (1,) * (4 - position)
    assert result.stop_reason == "length"


@pytest.mark.parametrize("source", ["target", "draft", "bonus", "correction"])
def test_stop_on_emitted_eos_only(source):
    target = TableModel(lambda prefix: 1 if source == "bonus" and len(prefix) == 1 else 4)
    draft = None if source == "target" else constant(4 if source == "draft" else 1)
    result = sample(
        target, [0], draft=draft, k=1 if source == "bonus" else 3, max_new_tokens=5, eos_token_id=4
    )
    assert result.token_ids == ((1, 4) if source == "bonus" else (4,))
    assert result.stop_reason == "eos" and len(result.rounds) == 1
    assert result.rounds[0].last_source == source
    if source == "draft":
        assert len(draft.calls) == 1


def test_rejected_eos_does_not_stop_generation():
    result = sample(constant(2), [0], draft=constant(4), k=4, max_new_tokens=2, eos_token_id=4)
    assert result.token_ids == (2, 2) and result.stop_reason == "length"
    assert all(s.proposed == (4,) and s.accepted == 0 for s in result.rounds)


def test_positive_part_and_fractional_acceptance(monkeypatch):
    p, q = torch.tensor([0.25, 0.25, 0.5, 0.0]), torch.tensor([0.5, 0.125, 0.125, 0.25])
    torch.testing.assert_close(_residual(p, q), torch.tensor([0.0, 0.25, 0.75, 0.0]))
    draws = iter([0.49, 0.5, 0.0, 0.999])
    monkeypatch.setattr(torch, "rand", lambda *a, **kw: torch.tensor(next(draws)))
    assert _accept(p, q, 0, None)
    assert not _accept(p, q, 0, None)
    assert not _accept(p, q, 3, None)
    assert _accept(p, q, 2, None)
    with pytest.raises(ArithmeticError):
        _residual(p, p)
    with pytest.raises(RuntimeError):
        _accept(q, p, 3, None)


def test_zero_budget_skips_both_models():
    target, draft = constant(2), constant(1)
    result = sample(target, [1], draft=draft, max_new_tokens=0)
    assert result.token_ids == result.rounds == () and not target.calls and not draft.calls


@pytest.mark.parametrize(
    "change",
    [
        {"temperature": 0},
        {"temperature": float("nan")},
        {"temperature": float("inf")},
        {"prompt": []},
        {"prompt": [-1]},
        {"eos_token_id": 5},
        {"max_new_tokens": -1},
        {"k": 0},
        {"k": 1.5},
        {"draft": TableModel(lambda prefix: 0, vocab=6)},
    ],
)
def test_invalid_settings(change):
    args = dict(prompt=[0], max_new_tokens=3)
    with pytest.raises(ValueError):
        sample(constant(1), **(args | change))


def test_invalid_distribution():
    with pytest.raises(ValueError, match="Invalid logits"):
        sample(constant([0.0] * 5), [1], max_new_tokens=1)


@pytest.mark.parametrize("use_cache", [False, True])
def test_correction_uses_the_two_distributions_at_the_rejected_position(monkeypatch, use_cache):
    # Temperature two transforms these squared weights to the probabilities below.
    target = TableModel(lambda prefix: 4 if len(prefix) == 1 else [4.0, 1.0, 16.0, 9.0, 0.0])
    draft = TableModel(lambda prefix: 4 if len(prefix) == 1 else [36.0, 1.0, 1.0, 4.0, 0.0])
    expected = iter(
        [
            ([0.0, 0.0, 0.0, 0.0, 1.0], 4),
            ([0.6, 0.1, 0.1, 0.2, 0.0], 0),
            ([0.0, 0.0, 0.75, 0.25, 0.0], 2),
        ]
    )

    def draw(probabilities, rng):
        weights, token = next(expected)
        torch.testing.assert_close(probabilities, torch.tensor(weights))
        return token

    monkeypatch.setattr("specdecode.sampling._draw", draw)
    monkeypatch.setattr(torch, "rand", lambda *args, **kwargs: torch.tensor(0.5))
    result = sample(
        target, [0], draft=draft, k=4, max_new_tokens=2, temperature=2, use_cache=use_cache
    )
    assert result.rounds == (Round((4, 0), 1, (4, 2), "correction"),)
    assert next(expected, None) is None


@pytest.mark.parametrize("use_cache", [False, True])
def test_bonus_is_conditioned_on_the_last_proposal(monkeypatch, use_cache):
    target = TableModel(lambda prefix: 1 if len(prefix) == 1 else [1.0, 0.0, 3.0, 0.0, 0.0])
    draft = constant(1)
    draws = []

    def draw(probabilities, rng):
        draws.append(probabilities)
        return int(probabilities.argmax())

    monkeypatch.setattr("specdecode.sampling._draw", draw)
    result = sample(target, [4], draft=draft, k=1, max_new_tokens=2, use_cache=use_cache)
    assert result.rounds == (Round((1,), 1, (1, 2), "bonus"),)
    assert len(draws) == 2
    torch.testing.assert_close(draws[-1], torch.tensor([0.25, 0.0, 0.75, 0.0, 0.0]))


def test_training_mode_is_rejected():
    target = constant(1)
    target.training = True
    with pytest.raises(ValueError, match="eval"):
        sample(target, [1], max_new_tokens=1)
