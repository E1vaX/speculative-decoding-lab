# How a decoding round works

## Commit one prefix

The target has computed the committed prefix except for its last token. With two guesses, one target forward consumes the pending token and both guesses. Three predictions are available. The first disagreement decides which prefix to keep.

| Target predictions | Draft | Emit | Next action |
|---|---|---|---|
| A, B, C | A, B | A, B, C | Use the bonus C and catch up the draft. |
| A, D, E | A, B | A, D | Discard B. E depended on B and is invalid. |
| D, B, C | A, B | D | Discard both guesses. |
| A, EOS, C | A, EOS | A, EOS | Stop before C. |

A device reduction combines the emitted length and stop flag into a signed count. This limits the ordinary greedy round to one host decision. The confidence variant also checks a score threshold while proposing.

## Keep storage stable

`FixedKV` allocates each layer's key and value tensors once. The cursor gives the valid prefix. Rejection moves the cursor backward. A causal mask hides stale entries until an indexed write replaces them. [Cache tests](../tests/test_greedy_graph.py) exercise the cursor and stale entries.

After A and B have both been accepted, the draft has read A to predict B. It has read neither B nor the bonus C. Its next forward therefore consumes **two** committed positions. Skipping additional rounds widens this gap.

A replay entry is keyed by query width, number of rows retained, and attention mode. Copies update token IDs, positions and masks at fixed addresses. Captured kernels consume current values. Prefill and missing shapes use eager forwards. The grouped draft folds query groups into the matrix row dimension instead of physically repeating key and value heads.

## Price a return to drafting

For length k, let pᵢ be the chance that guess i matches conditional on earlier matches. The expected progress is

```text
A(k) = 1 + p₁ + p₁p₂ + … + p₁…pₖ
cost = (T(k+1) + k D(1) + delta) / A(k) + recovery / remaining
```

The first token of progress is a correction or bonus. After rejection, later guesses have no valid observation. Counts for this suffix stay unchanged except for exponential decay. A two-position catch-up replaces the first D(1) with D(2). Larger gaps and a cold draft use a surcharge over a normal step. The controller requires a predicted 5% saving to draft.

Dividing recovery by the remaining budget can be optimistic. If the decoder switches back after one round, the saving has little time to accumulate. A useful next experiment would measure how long the next drafting period lasts and test a switching threshold on a fresh split.

## Sample the target law

For a token x proposed by q, accept with probability min(1, p(x)/q(x)). Accepted mass equals min(p(x), q(x)). A rejection samples from the normalized positive part of p − q. The rejection probability equals the sum of these positive differences, so the correction contributes exactly the missing mass. Discard the unverified suffix before drawing again.

[The sampler](../specdecode/sampling.py) accumulates the inverse CDF in float64 and uses an explicit generator. [The finite checks](../specdecode/exhaustive.py) compare joint sequence probabilities, including early exits. Monte Carlo agreement on individual positions alone could miss errors in conditional transitions.

### Background

- [Leviathan et al., Fast Inference from Transformers via Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a.html)
- [Mamou et al., Dynamic Speculation Lookahead](https://proceedings.mlr.press/v262/mamou24a.html)
- [Huang et al., SpecDec++](https://arxiv.org/abs/2405.19715)
- [PyTorch CUDA graphs](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs)
