# Measurements and limits

## Why the smaller model lost

A 135M draft had 30 layers of width 576. The 1.7B target had 24 layers of width 2,048. In a cached single-token trace the draft launched 1,402 kernels and the target 1,078. The profiler lengthens both calls, so we also ran separate paired timings.

At lookahead two, 92 complete interior rounds gave the following decomposition in milliseconds per proposal. Each contribution is signed relative to an ordinary 18.358 ms target forward.

| Source | ms |
|---|---:|
| Single-position draft minus target | −0.136 |
| Extra position on the first draft call, split over two guesses | +1.047 |
| Nested generation outside model forwards | +1.839 |
| Cache crop and mask update | +0.127 |
| Remaining proposal work | +0.068 |
| **Total excess per guess** | **+2.945** |

Replay cut the median draft time at a 228-token prefix from 19.73 to 7.47 ms. A separate live loop used new tokens and real rejection decisions. Across four development cases, replaying both models reduced steady drafting from 16.75 to 7.17 ms per guess and accelerated the grouped speculative path by 1.678×. The matched graph target comparison yielded 1.126×. One long story still regressed.

## What transferred

The study used FP32, TF32 disabled, batch size one, and two MetaX C550 devices. Each request ran on one device. The calibration and development splits each had 12 prompts. The evaluation split contained 60 disjoint synthetic prompts drawn from the same task templates, with 10 per task and length cell. Tasks covered extraction, continuation and JSON generation.

Models, proposals and cost tables were fixed before evaluation. Request timings covered prefill, drafting, verification, policy decisions, rollback and stopping. Model loading, tokenization, capture, output display and queueing were excluded. Each prompt stayed on one GPU across methods. The reference was the corresponding graph target.

| Target / draft | Fixed 2 | Confidence | Adaptive |
|---|---:|---:|---:|
| 1.7B / 135M | **1.138** [1.122, 1.155] | 1.119 [1.098, 1.142] | 1.078 [1.057, 1.098] |
| 1.7B / 360M | 0.999 [0.987, 1.010] | 0.981 [0.958, 1.003] | 0.996 [0.996, 0.997] |
| 360M / 135M | 0.961 [0.945, 0.978] | 0.888 [0.863, 0.912] | 0.996 [0.995, 0.996] |

For each cap (32 and 128), divide the baseline median over three runs by the method median. Average the two ratios within a prompt, then over prompts. Brackets give 95% bootstrap intervals using 20,000 prompt draws of the full panel stratified by task. The primary comparison was adaptive against the graph target for 1.7B / 135M.

## Why the adaptive policy lost to fixed two

On the primary pair the controller beat target-only on 48 of 60 prompts and fixed two on eight. It chose either zero or two guesses, never four or eight. It accepted 9,063 of 14,190 guesses. Short inputs contributed 3.497 of the 3.746 extra seconds relative to fixed two. It bypassed every request on both weaker pairs.

A six-prompt ablation removed the cost of re-entry from the decision rule. The number of returns rose from 90 to 108. Including the charge improved the paired ratio by 1.017× [1.004, 1.030] relative to that ablation. A simpler alternative averaging costs across capacities also outperformed the full controller. Frequent recovery is only part of the explanation.

A local CPU sink exposed another trade-off. Median time to first token rose from 71.65 to 103.20 ms under the adaptive policy. Median time per subsequent token fell from 15.52 to 14.24 ms. The 95th percentile of pooled adjacent gaps increased from 15.79 to 33.42 ms as tokens arrived in bursts. Interactive applications may prefer target-only.

## Checks and scope

All 3,960 primary greedy runs and 744 diagnostics matched their native token sequences. Greedy parity preserves model errors. For example, 20 of 20 primary-target JSON outputs at cap 128 parsed, but only five matched all requested fields.

The separate stochastic experiment used 196,608 one-step draws across six prefixes, two temperatures and two decoders. None of 48 grouped distribution and acceptance tests rejected after Bonferroni correction. Differences inside a group can remain invisible. The eager cached sampler reached 27.45 tokens/s against 41.22 for direct sampling. The graph speedups above apply only to greedy generation.

These measurements describe a single accelerator family and a bounded offline workload. The demo runs its own one-prefix calibration. Use it to inspect invariants or collect new timings. It does not ship the private benchmark inputs or raw traces.
