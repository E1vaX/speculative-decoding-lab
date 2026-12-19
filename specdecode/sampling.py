"""Batch-one categorical decoding with Llama forward passes and an explicit RNG."""

from dataclasses import dataclass
import math
from typing import Sequence

import torch
from transformers import DynamicCache


@dataclass(frozen=True)
class Round:
    proposed: tuple[int, ...]
    accepted: int
    emitted: tuple[int, ...]
    # Source of the last emitted token.
    last_source: str


@dataclass(frozen=True)
class Sample:
    token_ids: tuple[int, ...]
    stop_reason: str
    rounds: tuple[Round, ...]


def _draw(probabilities, rng):
    # Inverse CDF in double precision keeps the tails of a peaked FP32 law.
    # A strict upper bound skips zero-mass bins, including a leading zero at u=0.
    cumulative = probabilities.cumsum(dim=0, dtype=torch.float64)
    u = torch.rand((), device=probabilities.device, dtype=torch.float64, generator=rng)
    return int(torch.searchsorted(cumulative / cumulative[-1], u, right=True).item())


def _accept(p, q, token, rng):
    proposal = q[token].item()
    if proposal <= 0:
        raise RuntimeError("A sampled proposal must have positive probability.")
    threshold = min(1.0, p[token].item() / proposal)
    return torch.rand((), device=p.device, generator=rng).item() < threshold


def _residual(p, q):
    weights = (p - q).clamp_min(0)
    total = weights.sum()
    if not total.item() > 0:
        raise ArithmeticError("A rejection requires positive residual mass.")
    return weights / total


class _Decoder:
    def __init__(self, model, temperature, use_cache):
        self.model = model
        self.temperature = temperature
        self.cache = DynamicCache() if use_cache else None

    def rollback(self, length):
        if self.cache is not None:
            self.cache.crop(length)
            if self.cache.get_seq_length() != length:
                raise RuntimeError("Cache did not retain the accepted prefix.")

    def probabilities(self, tokens, rows=1):
        # A live cache always represents a prefix of tokens. After a bonus the
        # draft still needs both the last proposal and that bonus on its next call.
        start = 0
        kwargs = {}
        if self.cache is not None:
            start = self.cache.get_seq_length()
            if len(tokens) - start < rows:
                raise RuntimeError("Cached prefix leaves too few verification positions.")
            kwargs["past_key_values"] = self.cache
            kwargs["cache_position"] = torch.arange(start, len(tokens), device=self.model.device)
        ids = torch.tensor([tokens[start:]], device=self.model.device, dtype=torch.long)
        output = self.model(
            input_ids=ids,
            use_cache=self.cache is not None,
            logits_to_keep=rows,
            return_dict=True,
            **kwargs,
        )
        if self.cache is not None:
            self.cache = output.past_key_values
            if self.cache is None or self.cache.get_seq_length() != len(tokens):
                raise RuntimeError("Expected a full-length dynamic KV cache.")
        logits = output.logits[0, -rows:].float()
        if logits.shape != (rows, self.model.config.vocab_size):
            raise ValueError("Unexpected number of logits or vocabulary size.")
        logits = logits - logits.amax(dim=-1, keepdim=True)
        probs = torch.softmax(logits / self.temperature, dim=-1)
        if not torch.isfinite(probs).all():
            raise ValueError("Invalid logits or temperature for categorical sampling.")
        return probs


def _speculative_round(target, draft, prefix, k, remaining, eos, rng):
    candidates, distributions = [], []
    for _ in range(min(k, remaining)):
        q = draft.probabilities(prefix + candidates)[0]
        token = _draw(q, rng)
        candidates.append(token)
        distributions.append(q)
        if token in eos:
            break

    # Row zero follows the original prefix. The last row predicts the bonus.
    scores = target.probabilities(prefix + candidates, rows=len(candidates) + 1)
    proposed = tuple(candidates)
    for i, token in enumerate(proposed):
        p, q = scores[i], distributions[i]
        if not _accept(p, q, token, rng):
            corrected = _draw(_residual(p, q), rng)
            # Neither cache has seen the correction. Its first forward is next round.
            target.rollback(len(prefix) + i)
            draft.rollback(len(prefix) + i)
            return Round(proposed, i, proposed[:i] + (corrected,), "correction")

    if proposed[-1] in eos or len(proposed) == remaining:
        return Round(proposed, len(proposed), proposed, "draft")
    bonus = _draw(scores[-1], rng)
    return Round(proposed, len(proposed), proposed + (bonus,), "bonus")


@torch.inference_mode()
def sample(
    target,
    prompt: Sequence[int],
    *,
    max_new_tokens: int,
    draft=None,
    k: int = 4,
    eos_token_id: int | Sequence[int] | None = None,
    temperature: float = 1.0,
    seed: int = 0,
    use_cache: bool = False,
) -> Sample:
    """Sample a continuation of a single unpadded prompt. Omit draft for target-only."""
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer.")
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer.")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive.")
    prefix = list(prompt)
    eos = (
        set()
        if eos_token_id is None
        else ({eos_token_id} if isinstance(eos_token_id, int) else set(eos_token_id))
    )
    vocab = target.config.vocab_size
    if not prefix or any(type(t) is not int or not 0 <= t < vocab for t in [*prefix, *eos]):
        raise ValueError("Supply a nonempty prompt and valid token IDs.")
    for model in (target, draft):
        if model is None:
            continue
        if model.training or model.device != target.device or model.config.vocab_size != vocab:
            raise ValueError("Use eval models on one device with the same vocabulary size.")

    rng = torch.Generator(device=target.device).manual_seed(seed)
    verifier = _Decoder(target, temperature, use_cache)
    assistant = _Decoder(draft, temperature, use_cache) if draft is not None else None
    rounds = []
    start = len(prefix)
    stop = "length"
    while len(prefix) - start < max_new_tokens:
        if assistant is None:
            token = _draw(verifier.probabilities(prefix)[0], rng)
            step = Round((), 0, (token,), "target")
        else:
            remaining = max_new_tokens - (len(prefix) - start)
            step = _speculative_round(verifier, assistant, prefix, k, remaining, eos, rng)
        prefix.extend(step.emitted)
        rounds.append(step)
        if prefix[-1] in eos:
            stop = "eos"
            break
    return Sample(tuple(prefix[start:]), stop, tuple(rounds))
