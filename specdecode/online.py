"""Request-local adaptive and confidence paths. No model downloads at import time."""

from time import perf_counter_ns

import torch

from .engine import Lane, decision
from .policy import Controller


class ConfidenceLane(Lane):
    def _predict(self, ids, pos, mask, keep):
        out = self.model(
            input_ids=ids,
            attention_mask=mask,
            cache_position=pos,
            position_ids=pos.unsqueeze(0),
            past_key_values=self.cache,
            use_cache=True,
            logits_to_keep=keep,
            return_dict=True,
        )
        token = out.logits.argmax(-1)
        prob = out.logits.float().softmax(-1).gather(-1, token.unsqueeze(-1)).squeeze(-1)
        # Compare both discrete decisions exactly during capture and replay.
        return torch.stack([token, (prob < 0.4).long()], -1)


def generate(dec, ids, draft, costs, cap, method="adaptive", diag=False):
    if ids.shape[0] != 1 or cap < 1 or ids.shape[1] + cap > dec.capacity:
        raise ValueError("One request within the allocated capacity is required")
    if method not in ("adaptive", "confidence", "forced", "average", "no_switch", "probe"):
        raise ValueError("Unknown policy")
    if (method == "confidence") != isinstance(draft, ConfidenceLane):
        raise ValueError("Confidence needs the probability-aware proposal lane")
    controller = Controller(costs, dec.capacity, method)
    target = dec.target
    target.reset()
    draft.reset()
    n = ids.size(1)
    limit = n + cap
    hist = dec.history
    hist[:, :n].copy_(ids)
    actions = []
    last = 0
    while n < limit:
        if diag:
            torch.cuda.synchronize()
            start = perf_counter_ns()
        before = perf_counter_ns()
        cursor = draft.cache.get_seq_length()
        gap = n - cursor
        initial = n == ids.size(1)
        k = (
            min(8, limit - n - 1)
            if method == "confidence"
            else controller.choose(limit - n, gap, cursor == 0, initial)
        )
        policy_ns = perf_counter_ns() - before
        if diag:
            begin = perf_counter_ns()
        m = 0
        recovery = 0.0
        for j in range(k):
            pos = draft.cache.get_seq_length()
            result = draft.forward(hist[:, pos : n + j], 1, True, True)
            if diag and j == 0 and not initial and last == 0:
                torch.cuda.synchronize()
                recovery = (perf_counter_ns() - begin) * 1.0e-6
            if method == "confidence":
                hist[:, n + j : n + j + 1].copy_(result[:, :, 0])
                m += 1
                if result[0, 0, 1].item():
                    break
            else:
                hist[:, n + j : n + j + 1].copy_(result)
                m += 1
        if diag:
            torch.cuda.synchronize()
            middle = perf_counter_ns()
        prediction = target.forward(
            hist[:, target.cache.get_seq_length() : n + m], m + 1, True, False
        )
        if diag:
            torch.cuda.synchronize()
            end = perf_counter_ns()
        count = decision(prediction, hist[:, n : n + m], dec.eos, dec.offsets)
        emitted = abs(count)
        accepted = emitted - 1
        if count < 0 and emitted <= m and hist[0, n + emitted - 1].item() == dec.eos:
            accepted += 1
        hist[:, n : n + emitted].copy_(prediction[:, :emitted])
        n += emitted
        if count > 0 and n < limit:
            target.rollback(n - 1)
            if m:
                draft.rollback(min(n - 1, draft.cache.get_seq_length()))
        post = perf_counter_ns()
        forecast = controller.round_ms(m, gap, cursor == 0, initial)
        controller.update(m, accepted)
        policy_ns += perf_counter_ns() - post
        row = [m, accepted, emitted, gap, forecast, policy_ns]
        if diag:
            torch.cuda.synchronize()
            done = perf_counter_ns()
            row.extend(
                [
                    (done - start) * 1.0e-6,
                    (middle - begin) * 1.0e-6,
                    (end - middle) * 1.0e-6,
                    recovery,
                    (done - end) * 1.0e-6,
                ]
            )
        actions.append(row)
        last = m
        if count < 0:
            break
    return hist[:, ids.size(1) : n].clone(), actions
