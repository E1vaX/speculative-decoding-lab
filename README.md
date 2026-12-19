# Speculative decoding lab

**Can a 135M draft outrun a 1.7B target?** On a MetaX C550, the original proposal loop took **21.30 ms per candidate**. One ordinary target step took **18.36 ms**. A smaller model still had to launch more kernels, process a second input position after cache rollback, and pay the overhead of a nested generation loop.

This project implements speculative decoding around PyTorch model forwards. It uses fixed KV storage, logical rollback, grouped-query attention and graph replay. It includes a separate stochastic sampler and an online controller that can skip drafting or pay to resume it.

[Run it locally](#run-it-locally) · [Read the design](docs/design.md) · [Inspect the tests](tests) · [Understand the measurements](docs/measurements.md)

## What changed the result

| Experiment | Finding | Implication |
|---|---|---|
| One cached token, 228-token prefix | Draft median 19.73 → 7.47 ms with graph replay | Replaying a fixed sequence of GPU operations reversed the model ordering. |
| Live greedy decoding, four development requests | 1.678× over the same grouped speculative loop, 1.126× over an optimized target | The target benefits from graph replay too. |
| Held-out evaluation, 60 prompts, two output caps | **1.138×** for fixed two, **1.078×** for the online controller | Two proposals per round were the best default for this pair. |
| Cache recovery, same evaluation | 603 returns to drafting. Short prompts accounted for 93.4% of the time lost to fixed two. | Skipping a draft can make a later round more expensive. |

All greedy speed ratios use wall-clock request times after warm-up. The held-out baseline runs **the target with graph replay**, with the same batch size, precision, prompt and output cap. The figures are from a separate frozen benchmark. This repository provides standalone implementations, tests and a live demo. The demo calibrates on your machine and makes no assumption about your hardware's speedup.

## Run it locally

Use Python 3.11 with a fresh virtual environment. The default demo creates two small Llama models with seeded random weights and uses fixed input IDs. Once dependencies are installed it runs offline on CPU.

```sh
python -m pip install -r requirements.txt
python -m specdecode.demo --cap 16 --repeats 3
python -m pytest -q
```

Look for `parity: true`. Each timed method must match native Transformers greedy generation, including EOS. The default demo also verifies a cached and uncached sampling trace. Inspect `adaptive_actions` for the number of guesses each round, `adaptive_trace` for acceptance, cache gaps and returns, and `target_over_method` for the local ratio of medians. Zero guesses means a target-only step. A random draft often loses or stays disabled.

To check entire output distributions on finite examples, run

```sh
python -m specdecode.exhaustive
```

Each of six examples runs with and without a draft. The verifier enumerates random branches and compares the probability of each completed sequence with its target probability. The output includes rational and floating-point total variation distances.

### Optional live model run

Use a compatible GPU build of PyTorch and sufficient memory for both FP32 models, caches, and graph pools. The first run downloads pinned [SmolLM2 Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) snapshots. The largest pair needs roughly 7 GiB for weights alone. The original benchmark used 64 GiB devices. The standalone GPU path depends on backend support for graph capture.

```sh
python -m specdecode.demo --pair 1.7B/135M --device cuda --graph --cap 32 --repeats 5 --prompt "Give three examples of renewable energy."
```

Other pairs are `1.7B/360M` and `360M/135M`. Omit `--graph` to measure eager execution. Use one process at a time on an idle device. The local cost probe uses one prefix and a starting match probability of 0.75. Recalibration can change the action trace between runs.

## Code map

| File | What to inspect |
|---|---|
| [engine.py](specdecode/engine.py) | Static KV writes, cursor rollback, grouped attention, capture and replay, prefix commitment |
| [online.py](specdecode/online.py) | Re-entry after bypass and a matched confidence baseline |
| [policy.py](specdecode/policy.py) | Conditional match counts, expected progress and cost per emitted token |
| [sampling.py](specdecode/sampling.py) | Acceptance, positive residual resampling, bonus tokens and cache correction |
| [exhaustive.py](specdecode/exhaustive.py) | Exact finite-tree validation through the implementation |
| [demo.py](specdecode/demo.py) | Pinned revisions, local cost probe, shuffled measurement and independent token reference |

The implementation targets batch-one, single-threaded inference and the Transformers 4.49 Llama interface. The attention hook is process-wide while active. Avoid overlapping calls. Continuous batching, distributed serving, and stochastic graph replay are outside this implementation.
