"""Regression tests for greedy commitment, model calls and reusable graph buffers."""

from itertools import product
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from specdecode.engine import Decoder, Lane, attention, decision, grouped_attention, ORIGINAL


@pytest.fixture(scope="module")
def models():
    def model(kv):
        cfg = LlamaConfig(
            vocab_size=37,
            hidden_size=48,
            intermediate_size=64,
            num_attention_heads=6,
            num_key_value_heads=kv,
            num_hidden_layers=2,
            max_position_embeddings=96,
            attn_implementation="eager",
            initializer_range=0.07,
        )
        return LlamaForCausalLM(cfg).eval()

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5567)
        return model(6), model(2)


def test_greedy_decision_exhaustive():
    eos = 2
    for m in range(4):
        offsets = torch.arange(1, m + 2)[None]
        for seq in product(range(3), repeat=2 * m + 1):
            guesses, expected = seq[:m], seq[m:]
            for j, token in enumerate(expected):
                if token == eos or j == m or guesses[j] != token:
                    answer = -(j + 1) if token == eos else j + 1
                    break
            assert (
                decision(torch.tensor([expected]), torch.tensor([guesses]), eos, offsets) == answer
            )


@pytest.mark.parametrize("width", [1, 2, 7])
def test_grouped_matches_expansion(width):
    rng = torch.Generator().manual_seed(width)
    q = torch.randn(1, 6, width, 8, generator=rng)
    k, v = [torch.randn(1, 2, 13, 8, generator=rng) for _ in range(2)]
    mask = torch.full((1, 1, width, 13), -1.0e20).triu_(2)
    module = SimpleNamespace(training=False, num_key_value_groups=3)
    actual = grouped_attention(module, q, k, v, mask, 8**-0.5)
    expected = ORIGINAL(module, q, k, v, mask, 8**-0.5)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=1.0e-5, atol=1.0e-6)


@torch.inference_mode()
def reference(target, ids, cap, eos):
    history = ids.clone()
    for _ in range(cap):
        token = target(history, use_cache=False).logits[:, -1:].argmax(-1)
        history = torch.cat([history, token], dim=1)
        if token.item() == eos:
            break
    return history[:, ids.size(1) :]


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("k", [0, 1, 2, 4, 8])
@torch.inference_mode()
def test_eager_greedy_matches_uncached_target(models, fixed, k):
    decoder = Decoder(models, 32, -1, fixed)
    for prefix, cap in [([2, 4, 15, 11], 13), ([3], 4), ([4, 16, 2], 1)]:
        ids = torch.tensor([prefix])
        with attention(True):
            out, record = decoder.generate(ids, cap, k, grouped=True, diagnostic=True)
        assert torch.equal(out, reference(models[0], ids, cap, -1))
        assert record["reads"] == len(record["rounds"])
        assert sum(r["emitted"] for r in record["rounds"]) == cap
        for row in record["rounds"]:
            assert row["t_start"] in (0, row["length"] - 1)
            if row["m"] and row["d_start"]:
                assert row["length"] - row["d_start"] in (1, 2)


@torch.inference_mode()
def test_full_acceptance_bonus_rejection_and_sync_count(models):
    target, draft = models
    ids = torch.tensor([[3, 5, 9, 14]])
    exact = Decoder((target, target), 32, -1)
    want = reference(target, ids, 15, -1)
    same, log = exact.generate(ids, 15, 4, diagnostic=True)
    assert torch.equal(want, same)
    assert [r["emitted"] for r in log["rounds"]] == [5, 5, 5]
    assert log["rounds"][1]["d_start"] == log["rounds"][1]["length"] - 2
    dec = Decoder((target, draft), 32, -1)
    fast, rec = dec.generate(ids, 15, 4, target_graph=True, draft_graph=True, diagnostic=True)
    slow, serial = dec.generate(ids, 15, 4, serial=True, diagnostic=True)
    assert torch.equal(fast, slow) and torch.equal(fast, want)
    assert rec["target"]["rewound"] > 0 and rec["draft"]["rollback"] > 0
    assert rec["target"]["fallback"] > 0 and rec["draft"]["fallback"] > 0
    assert serial["reads"] - rec["reads"] == sum(r["m"] for r in rec["rounds"])


@torch.inference_mode()
def test_early_eos_and_rollback_poison(models):
    ids = torch.tensor([[4, 9, 1, 7]])
    target, _ = models
    eos = int(reference(target, ids, 1, -1).item())
    decoder = Decoder(models, 18, eos)
    tokens, _ = decoder.generate(ids, 12, 4)
    assert tokens.tolist() == [[eos]]
    lane = Lane(target, 24)
    _ = lane.forward(torch.tensor([[5, 3, 7, 15, 3, 2]]), 1)
    lane.rollback(3)
    for cache in lane.cache.key_cache + lane.cache.value_cache:
        cache[:, :, 3:].fill_(37.0)
    prediction = lane.forward(torch.tensor([[11, 12]]), 2)
    truth = target(torch.tensor([[5, 3, 7, 11, 12]]), use_cache=False).logits[:, -2:].argmax(-1)
    assert torch.equal(prediction, truth)


@torch.inference_mode()
def test_bad_lengths_and_capture(models):
    decoder = Decoder(models, 8, 2)
    ids = torch.ones(1, 5, dtype=torch.long)
    for cap, k in [(4, 0), (0, 2), (1, -1)]:
        with pytest.raises(ValueError):
            decoder.generate(ids, cap, k)
    with pytest.raises(ValueError):
        decoder.target.capture(1, 1, False)
    with pytest.raises(ValueError):
        decoder.target.rollback(1)
    with pytest.raises(ValueError):
        decoder.target.forward(ids, 6)
