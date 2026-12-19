"""Batch-one greedy decoding with live KV caches and optional graph replay."""

from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter
from unittest.mock import patch

import torch
from transformers import DynamicCache
from transformers.models.llama import modeling_llama as llama

ORIGINAL = llama.eager_attention_forward


def grouped_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    """Fold query groups into the row dimension to avoid expanding KV heads."""
    if module.num_key_value_groups == 1:
        return ORIGINAL(module, query, key, value, attention_mask, scaling, dropout, **kw)
    if dropout or module.training:
        raise ValueError("Grouped attention only supports inference")
    batch, heads, width, dim = query.shape
    kv, length = key.size(1), key.size(2)
    grouped = query.reshape(batch, kv, -1, dim)
    scores = (
        torch.matmul(grouped, key.transpose(-1, -2)).view(batch, heads, width, length) * scaling
    )
    if attention_mask is not None:
        scores = scores + attention_mask[..., :length]
    probs = scores.softmax(dim=-1, dtype=torch.float32).to(query.dtype)
    out = torch.matmul(probs.view(batch, kv, -1, length), value)
    return out.view(batch, heads, width, dim).transpose(1, 2).contiguous(), probs


@contextmanager
def attention(grouped):
    # Scope the Transformers 4.49 hook to one single-threaded measurement.
    if grouped:
        with patch.object(llama, "eager_attention_forward", grouped_attention):
            yield
    else:
        yield


class FixedKV(DynamicCache):
    """A fixed allocation with logical rollback. Future rows stay masked until overwritten."""

    def __init__(self, model, capacity):
        super().__init__()
        cfg = model.config
        shape = (1, cfg.num_key_value_heads, capacity, cfg.hidden_size // cfg.num_attention_heads)
        for _ in range(cfg.num_hidden_layers):
            self.key_cache.append(torch.zeros(shape, device=model.device, dtype=model.dtype))
            self.value_cache.append(torch.zeros_like(self.key_cache[-1]))
        self.length = 0

    def get_seq_length(self, layer_idx=0):
        return self.length

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        index = cache_kwargs["cache_position"]
        keys, values = self.key_cache[layer_idx], self.value_cache[layer_idx]
        keys.index_copy_(2, index, key_states)
        values.index_copy_(2, index, value_states)
        return keys, values

    def crop(self, length):
        if not 0 <= length <= self.length:
            raise ValueError("Invalid cache rollback")
        self.length = length


@dataclass
class Recording:
    graph: object
    ids: torch.Tensor
    positions: torch.Tensor
    mask: torch.Tensor
    predictions: torch.Tensor

    def run(self, ids, positions, mask):
        self.ids.copy_(ids)
        self.positions.copy_(positions)
        self.mask.copy_(mask)
        self.graph.replay()
        return self.predictions


class Lane:
    """One model, one capacity, a cache shared by all its query shapes."""

    def __init__(self, model, capacity, fixed=True):
        if model.training or capacity < 1 or capacity > model.config.max_position_embeddings:
            raise ValueError("Expected an eval model and valid capacity")
        self.model = model
        self.capacity = capacity
        self.fixed = fixed
        self.cache = FixedKV(model, capacity) if fixed else DynamicCache()
        self.positions = torch.arange(capacity, device=model.device)
        self.mask = torch.full(
            (capacity, capacity),
            torch.finfo(model.dtype).min,
            device=model.device,
            dtype=model.dtype,
        ).triu_(1)[None, None]
        self.recordings = {}
        self.reset()

    def reset(self):
        self.cache.crop(0)
        self.counts = dict(prefill=0, eager=0, replay=0, fallback=0, rollback=0, rewound=0)

    def rollback(self, length):
        old = self.cache.get_seq_length()
        if not 0 <= length <= old:
            raise ValueError("Cache cannot advance without a forward")
        if length < old:
            self.cache.crop(length)
            self.counts["rollback"] += 1
            self.counts["rewound"] += old - length

    def _predict(self, ids, pos, mask, keep):
        output = self.model(
            input_ids=ids,
            attention_mask=mask,
            cache_position=pos,
            position_ids=pos.unsqueeze(0),
            past_key_values=self.cache,
            use_cache=True,
            logits_to_keep=keep,
            return_dict=True,
        )
        return output.logits.argmax(-1)

    def capture(self, width, keep, grouped):
        if not self.fixed or self.model.device.type != "cuda":
            raise ValueError("Capture requires a fixed cache on a CUDA-compatible device")
        if self.cache.length or not 1 <= keep <= width <= self.capacity:
            raise ValueError("Capture requires a reset cache and valid query shape")
        key = width, keep, grouped
        if key in self.recordings:
            raise ValueError("Duplicate graph")
        ids = torch.zeros((1, width), device=self.model.device, dtype=torch.long)
        pos = self.positions[:width].clone()
        mask = self.mask[:, :, :width].clone()
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.current_stream()
        with attention(grouped):
            for _ in range(3):
                ref = self._predict(ids, pos, mask, keep)
            torch.cuda.synchronize()
            with torch.cuda.graph(graph, stream=stream):
                pred = self._predict(ids, pos, mask, keep)
            graph.replay()
            torch.cuda.synchronize()
            if not torch.equal(ref, pred):
                raise RuntimeError("Capture disagrees with eager")
        self.recordings[key] = Recording(graph, ids, pos, mask, pred)

    def forward(self, ids, keep, replay=False, grouped=False):
        width = ids.size(1)
        start = self.cache.get_seq_length()
        end = start + width
        if ids.size(0) != 1 or end > self.capacity or not 1 <= keep <= width:
            raise ValueError("Invalid query or capacity overflow")
        pos = self.positions[start:end]
        mask = self.mask[:, :, start:end, : self.capacity if self.fixed else end]
        key = width, keep, grouped
        if start and replay and key in self.recordings:
            self.counts["replay"] += 1
            out = self.recordings[key].run(ids, pos, mask)
        else:
            path = "prefill" if not start else ("fallback" if replay else "eager")
            self.counts[path] += 1
            out = self._predict(ids, pos, mask, keep)
        if self.fixed:
            self.cache.length = end
        return out


def decision(pred, guessed, eos, offsets):
    """Return a signed count. A negative count means EOS is committed."""
    width = pred.size(1)
    if width == 1:
        return -1 if pred[0, 0].item() == eos else 1
    # The first mismatch is the correction. After full acceptance the last row is a bonus.
    stop = torch.cat((guessed != pred[:, :-1], offsets[:, :1] == 1), dim=1)
    ending = pred == eos
    # Rank termination candidates by position, breaking ties in favor of EOS.
    order = offsets[:, :width]
    code = torch.where(stop | ending, order * 2 + (~ending).long(), 2 * (width + 1)).amin().item()
    return code // 2 if code % 2 else -(code // 2)


class Decoder:
    def __init__(self, models, capacity, eos, fixed=True):
        self.target, self.draft = [Lane(model, capacity, fixed) for model in models]
        self.capacity, self.eos = capacity, eos
        device = models[0].device
        self.history = torch.empty((1, capacity), dtype=torch.long, device=device)
        self.offsets = torch.arange(1, capacity + 1, device=device).unsqueeze(0)

    def generate(
        self,
        ids,
        cap,
        k=0,
        draft_graph=False,
        target_graph=False,
        grouped=False,
        serial=False,
        diagnostic=False,
    ):
        length = ids.size(1)
        limit = length + cap
        if ids.size(0) != 1 or length == 0 or cap < 1 or limit > self.capacity or k < 0:
            raise ValueError("Require one nonempty request within capacity")
        history = self.history
        history[:, :length].copy_(ids)
        target, draft = self.target, self.draft
        target.reset()
        draft.reset()
        rounds, reads = [], 0
        while length < limit:
            m = min(k, limit - length - 1)
            d_start = draft.cache.get_seq_length()
            t_start = target.cache.get_seq_length()
            if diagnostic:
                torch.cuda.synchronize() if ids.is_cuda else None
                start = perf_counter()
            for j in range(m):
                begin = draft.cache.get_seq_length()
                guess = draft.forward(history[:, begin : length + j], 1, draft_graph, grouped)
                if serial:
                    history[0, length + j] = guess[0, 0].item()
                    reads += 1
                else:
                    history[:, length + j : length + j + 1].copy_(guess)
            if diagnostic:
                torch.cuda.synchronize() if ids.is_cuda else None
                mid = perf_counter()
            pred = target.forward(history[:, t_start : length + m], m + 1, target_graph, False)
            if diagnostic:
                torch.cuda.synchronize() if ids.is_cuda else None
                end = perf_counter()
            chosen = decision(pred, history[:, length : length + m], self.eos, self.offsets)
            reads += 1
            count = abs(chosen)
            if diagnostic:
                rounds.append(
                    dict(
                        length=length,
                        m=m,
                        t_start=t_start,
                        d_start=d_start,
                        proposed=history[0, length : length + m].tolist(),
                        target=pred[0].tolist(),
                        emitted=count,
                        eos=chosen < 0,
                        draft_ms=(mid - start) * 1e3,
                        verify_ms=(end - mid) * 1e3,
                    )
                )
            history[:, length : length + count].copy_(pred[:, :count])
            length += count
            if chosen < 0 or length == limit:
                break
            target.rollback(length - 1)
            if m:
                draft.rollback(min(length - 1, draft.cache.get_seq_length()))
        return history[:, ids.size(1) : length].clone(), dict(
            target=target.counts.copy(), draft=draft.counts.copy(), reads=reads, rounds=rounds
        )
