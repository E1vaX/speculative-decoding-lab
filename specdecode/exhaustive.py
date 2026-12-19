"""Enumerate all reachable random decisions, including discarded proposal suffixes."""

from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
import json
from types import SimpleNamespace
from unittest.mock import patch

import torch

from specdecode.sampling import sample


# Token 2 is EOS. Counts in each row give a rational conditional law.
CASES = {
    "identical": ([(2, 1, 1), (1, 3, 0)], [(2, 1, 1), (1, 3, 0)], 2, 4),
    "disjoint": ([(0, 1, 0), (0, 0, 1)], [(1, 0, 0)], 3, 4),
    "late_rejection": ([(1, 0, 0), (0, 1, 0), (0, 0, 1)], [(1, 0, 0)], 3, 4),
    "mixed": ([(3, 2, 1), (0, 1, 2), (2, 1, 1)], [(1, 3, 2), (3, 2, 0), (2, 0, 1)], 2, 4),
    "eos_rejected": ([(1, 2, 0), (0, 2, 1)], [(0, 0, 1)], 1, 3),
    "cap_inside_block": ([(1, 3, 1), (2, 1, 1)], [(2, 1, 2), (1, 3, 0)], 4, 2),
}


def weights(table, prefix):
    return table[(len(prefix) + 2 * sum(prefix)) % len(table)]


def exact_law(table, cap):
    result = {}

    def expand(prefix, mass):
        if len(prefix) == cap or prefix[-1:] == (2,):
            result[prefix] = mass
            return
        row = weights(table, prefix)
        for i, value in enumerate(row):
            if value:
                expand(prefix + (i,), mass * F(value, sum(row)))

    expand((), F(1))
    return result


def rational_speculative(p, q, k, cap):
    """Independent fraction-only expansion of all draft blocks and decisions."""
    result = defaultdict(F)

    def law(table, prefix):
        counts = weights(table, prefix)
        return [F(c, sum(counts)) for c in counts]

    def blocks(prefix, block, probability):
        if len(prefix + block) == cap or block[-1:] == (2,) or len(block) == k:
            yield block, probability
            return
        for token, chance in enumerate(law(q, prefix + block)):
            if chance:
                yield from blocks(prefix, block + (token,), probability * chance)

    def visit(prefix, mass):
        if len(prefix) == cap or prefix[-1:] == (2,):
            result[prefix] += mass
            return
        for block, weight in blocks(prefix, (), mass):
            current = prefix
            for token in block:
                a, b = law(p, current), law(q, current)
                accept = min(F(1), a[token] / b[token])
                if accept < 1:
                    residual = [max(F(0), x - y) for x, y in zip(a, b)]
                    for j, value in enumerate(residual):
                        if value:
                            visit(current + (j,), weight * (1 - accept) * value / sum(residual))
                weight *= accept
                current += (token,)
                if not weight:
                    break
            if not weight:
                continue
            if len(current) == cap or current[-1] == 2:
                visit(current, weight)
            else:
                for j, value in enumerate(law(p, current)):
                    if value:
                        visit(current + (j,), weight * value)

    visit((), F(1))
    return dict(result)


class Toy:
    device = torch.device("cpu")
    config = SimpleNamespace(vocab_size=3)
    training = False

    def __init__(self, table):
        self.table = table

    def __call__(self, input_ids, logits_to_keep, use_cache, return_dict):
        assert not use_cache
        context = tuple(input_ids[0, 1:].tolist())
        counts = [
            weights(self.table, context[:i])
            for i in range(len(context) + 1 - logits_to_keep, len(context) + 1)
        ]
        return SimpleNamespace(logits=torch.tensor([counts], dtype=torch.float32).log())


class Branch(Exception):
    pass


class Decisions:
    """Replay a path until the sampler requests an as-yet unspecified draw."""

    def choose(self, values):
        if self.index < len(self.path):
            choice = self.path[self.index]
            self.index += 1
            return choice
        # Reconstruct the exact rational at each primitive, and also carry
        # the original floating-point probabilities down the same tree.
        total = sum(values)
        raw = [v / total for v in values]
        fractions = [F(v).limit_denominator(512) for v in raw]
        assert sum(fractions) == 1 and all(abs(float(f) - v) < 1e-6 for f, v in zip(fractions, raw))
        raise Branch([(i, f, v) for i, (f, v) in enumerate(zip(fractions, raw)) if v > 0])

    def categorical(self, probs, generator):
        return self.choose(probs.tolist())

    def item(self):
        return self

    def __lt__(self, threshold):
        assert 0 <= threshold <= 1
        return bool(self.choose([1 - threshold, threshold]))


@lru_cache(maxsize=None)
def enumerate_case(name, assisted=True):
    p, q, k, cap = CASES[name]
    target, draft = Toy(p), Toy(q) if assisted else None
    expected = exact_law(p, cap)
    if assisted:
        assert rational_speculative(p, q, k, cap) == expected
    distribution, numerical = defaultdict(F), defaultdict(float)
    decisions = Decisions()
    stack = [((), F(1), 1.0)]
    events = set()
    leaves = 0
    with (
        patch("specdecode.sampling._draw", decisions.categorical),
        patch.object(torch, "rand", lambda *args, **kwargs: decisions),
    ):
        while stack:
            path, mass, fp = stack.pop()
            decisions.path, decisions.index = path, 0
            try:
                output = sample(target, [0], draft=draft, max_new_tokens=cap, k=k, eos_token_id=2)
            except Branch as branch:
                for choice, prob, raw in branch.args[0]:
                    stack.append((path + (choice,), mass * prob, fp * raw))
                continue
            leaves += 1
            ids = output.token_ids
            assert 2 not in ids[:-1] and 0 < len(ids) <= cap
            assert output.stop_reason == ("eos" if ids[-1] == 2 else "length")
            for step in output.rounds:
                events.add(step.last_source)
                if step.last_source == "correction":
                    events.add("reject_" + str(step.accepted + 1))
            distribution[ids] += mass
            numerical[ids] += fp
    support = set(expected) | set(distribution)
    tv = sum(abs(distribution[x] - expected.get(x, 0)) for x in support) / 2
    fp_tv = sum(abs(numerical[x] - float(expected.get(x, 0))) for x in support) / 2
    assert sum(distribution.values()) == 1 and tv == 0 and fp_tv < 1e-6
    return dict(
        case=name,
        assisted=assisted,
        leaves=leaves,
        events=sorted(events),
        k=k,
        cap=cap,
        exact_tv=str(tv),
        fp_tv=fp_tv,
        outcomes=[
            dict(
                ids=x,
                target=str(expected.get(x, 0)),
                observed=str(distribution[x]),
                fp=numerical[x],
            )
            for x in sorted(support)
        ],
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    result = [enumerate_case(name, mode) for name in CASES for mode in (False, True)]
    print(json.dumps(result, indent=2))
