"""Compare cache contents, unpadded query positions and next-token scores."""

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from specdecode.sampling import sample
from test_sampling import TableModel, constant


@pytest.mark.parametrize("position", [0, 1, 2])
def test_both_caches_drop_rejected_suffix(position):
    target = TableModel(lambda prefix: 2 if len(prefix) == position + 1 else 1)
    draft = constant(1)
    result = sample(target, [0], draft=draft, k=3, max_new_tokens=7, use_cache=True)
    accepted_prefix = (0,) + (1,) * position
    assert result.rounds[0].accepted == position
    assert draft.calls[3] == (accepted_prefix, (2,))
    assert target.calls[1] == (accepted_prefix, (2, 1, 1, 1))
    assert result.token_ids == (1,) * position + (2,) + (1,) * (6 - position)


def test_cache_catches_up_after_bonus():
    target = TableModel(lambda prefix: len(prefix) % 5)
    draft = TableModel(target.rule)
    result = sample(target, [0], draft=draft, k=2, max_new_tokens=6, use_cache=True)
    assert result.token_ids == (1, 2, 3, 4, 0, 1)
    assert target.calls == [((), (0, 1, 2)), ((0, 1, 2), (3, 4, 0))]
    assert draft.calls[2] == ((0, 1), (2, 3))


def test_cached_target_reads_each_token_once():
    target = constant(1)
    sample(target, [3, 0], max_new_tokens=3, use_cache=True)
    assert target.calls == [((), (3, 0)), ((3, 0), (1,)), ((3, 0, 1), (1,))]


@pytest.mark.parametrize("k", [1, 2, 4, 8])
@pytest.mark.parametrize("eos", [None, 0, [1, 3]])
def test_stochastic_table_paths_agree(k, eos):
    target = TableModel(lambda prefix: [1.0, 0.0, 3.0, 4.0, (sum(prefix) % 3) + 1.0])
    draft = TableModel(lambda prefix: [3.0, 6.0, 2.0, 0.0, (len(prefix) % 2) + 1.0])
    for seed in range(6):
        args = dict(
            draft=draft, max_new_tokens=12, temperature=0.85, eos_token_id=eos, k=k, seed=seed
        )
        reference = sample(target, [4, 3], **args)
        assert sample(target, [4, 3], use_cache=True, **args) == reference


@pytest.fixture(scope="module")
def tiny_models():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(67)
            config = LlamaConfig(
                vocab_size=31,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=128,
                initializer_range=0.12,
                attn_implementation="eager",
            )
            yield LlamaForCausalLM(config).eval(), LlamaForCausalLM(config).eval()
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("assisted", [False, True])
def test_llama_checks_every_cached_logit_against_full_context(tiny_models, assisted, monkeypatch):
    target, draft = tiny_models
    layers = (target, draft) if assisted else (target,)
    snapshots = {model: [] for model in layers}
    cached = {model: [] for model in layers}

    def fail_generate(*args, **kwargs):
        pytest.fail("The sampler must not call generate().")

    def collect(model, args, kwargs, output):
        records = cached if kwargs["use_cache"] else snapshots
        records[model].append(output.logits.detach().clone())

    for model in layers:
        monkeypatch.setattr(model, "generate", fail_generate)
    handles = [model.register_forward_hook(collect, with_kwargs=True) for model in layers]
    args = dict(draft=draft if assisted else None, max_new_tokens=23, seed=37, k=3)
    state = torch.random.get_rng_state()
    try:
        reference = sample(target, [2, 4, 7, 3], **args)
        actual = sample(target, [2, 4, 7, 3], use_cache=True, **args)
    finally:
        for handle in handles:
            handle.remove()
    assert torch.equal(state, torch.random.get_rng_state())
    assert actual == reference
    if assisted:
        assert {"correction", "bonus"} <= {step.last_source for step in actual.rounds}
    for model in layers:
        assert len(snapshots[model]) == len(cached[model]) > 1
        for full, incremental in zip(snapshots[model], cached[model]):
            torch.testing.assert_close(full, incremental, rtol=1e-5, atol=3e-6)
