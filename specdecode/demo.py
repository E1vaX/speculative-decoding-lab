"""Run greedy parity checks and compare the proposal policies in one process."""

import argparse
import json
import random
from contextlib import contextmanager
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
from transformers.models.llama import modeling_llama as llama

from .engine import Decoder, ORIGINAL, grouped_attention
from .online import ConfidenceLane, generate
from .sampling import sample

MODELS = {
    "1.7B": "31b70e2e869a7173562077fd711b654946d38674",
    "360M": "a10cc1512eabd3dde888204e902eca88bddb4951",
    "135M": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
}


def tiny():
    def model(heads, layers):
        cfg = LlamaConfig(
            vocab_size=64,
            hidden_size=48,
            intermediate_size=80,
            num_hidden_layers=layers,
            num_attention_heads=6,
            num_key_value_heads=heads,
            max_position_embeddings=256,
            attn_implementation="eager",
        )
        return LlamaForCausalLM(cfg).eval()

    return (model(6, 3), model(2, 1)), [3, 17, 25, 9], -1


def load_pair(pair, prompt):
    models, tokenizers = [], []
    for size in pair.split("/"):
        repo = f"HuggingFaceTB/SmolLM2-{size}-Instruct"
        kw = dict(revision=MODELS[size], trust_remote_code=False)
        tokenizers.append(AutoTokenizer.from_pretrained(repo, **kw))
        models.append(
            LlamaForCausalLM.from_pretrained(
                repo,
                use_safetensors=True,
                torch_dtype=torch.float32,
                attn_implementation="eager",
                **kw,
            ).eval()
        )
    a, b = tokenizers
    if (
        a.get_vocab() != b.get_vocab()
        or a.all_special_ids != b.all_special_ids
        or a.chat_template != b.chat_template
    ):
        raise ValueError("Draft and target tokenizers differ")
    ids = a.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True)
    return models, ids, a.eos_token_id


@contextmanager
def draft_attention(model):
    def forward(layer, *args, **kwargs):
        fn = grouped_attention if layer.config is model.config else ORIGINAL
        return fn(layer, *args, **kwargs)

    with patch.object(llama, "eager_attention_forward", forward):
        yield


def measure(fn, sync):
    sync()
    start = perf_counter()
    result = fn()
    sync()
    return (perf_counter() - start) * 1000, result


def calibrate(dec, ids, sync):
    """Local cost probe with a neutral prior. Keep the probe outside request timing."""
    table = {"p": [0.75] * 8}
    for lane, draft in ((dec.target, False), (dec.draft, True)):
        tag = "D" if draft else "T"
        for width in [1, 2, 5, 9, 17] if draft else [1, 3, 5, 9]:
            times = []
            for _ in range(4):
                lane.reset()
                lane.forward(ids, 1, True, draft)
                query = ids[:, -1:].expand(1, width).contiguous()
                ms, _ = measure(
                    lambda: lane.forward(query, 1 if draft else width, True, draft), sync
                )
                times.append(ms)
            table[tag + str(width)] = median(times[1:])
        times = []
        for _ in range(4):
            lane.reset()
            times.append(measure(lambda: lane.forward(ids, 1, True, draft), sync)[0])
        table[tag + "pre"] = median(times[1:])
    return {str(dec.capacity): table}


@torch.inference_mode()
def compare(models, ids, cap, eos, graph, repeats):
    device = ids.device
    sync = torch.cuda.synchronize if device.type == "cuda" else lambda: None
    size = ids.size(1) + max(17, cap)
    dec = Decoder(models, size, eos)
    confidence = ConfidenceLane(models[1], size)
    if graph:
        for width in range(1, 10):
            dec.target.capture(width, width, False)
        for lane in (dec.draft, confidence):
            for width in (1, 2):
                lane.capture(width, 1, True)

    def run(name):
        if name in ("target", "fixed2"):
            k = 2 if name == "fixed2" else 0
            return dec.generate(
                ids, cap, k=k, target_graph=graph, draft_graph=graph and k > 0, grouped=k > 0
            )
        lane = confidence if name == "confidence" else dec.draft
        return generate(dec, ids, lane, costs, cap, name)

    reference = (
        models[0]
        .generate(
            ids,
            attention_mask=torch.ones_like(ids),
            do_sample=False,
            max_new_tokens=cap,
            eos_token_id=None if eos < 0 else eos,
            pad_token_id=0 if eos < 0 else eos,
            use_cache=True,
        )[0, ids.size(1) :]
        .tolist()
    )
    with draft_attention(models[1]):
        costs = calibrate(dec, ids, sync)
        times = {k: [] for k in ("target", "fixed2", "confidence", "adaptive")}
        for name in times:
            run(name)
        rng = random.Random(735)
        for _ in range(repeats):
            outputs = {}
            for name in rng.sample(list(times), len(times)):
                ms, (tokens, info) = measure(lambda: run(name), sync)
                outputs[name] = tokens[0].tolist()
                times[name].append(ms)
                if name == "adaptive":
                    actions = [row[0] for row in info]
                    detail = dict(
                        proposed=sum(actions),
                        accepted=sum(row[1] for row in info),
                        bypass_rounds=actions.count(0),
                        returns=sum(a == 0 and b > 0 for a, b in zip(actions, actions[1:])),
                        cache_gaps=[row[3] for row in info],
                    )
            for name, seq in outputs.items():
                if seq != reference:
                    raise AssertionError(f"Greedy divergence in {name}: {seq} vs {reference}")
    return dict(
        parity=True,
        output=outputs["target"],
        adaptive_actions=actions,
        adaptive_trace=detail,
        target_over_method={
            m: round(median(times["target"]) / median(v), 4) for m, v in times.items()
        },
        median_ms={m: round(median(v), 3) for m, v in times.items()},
        cost_probe_ms=costs[str(size)],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pair", choices=("tiny", "1.7B/135M", "1.7B/360M", "360M/135M"), default="tiny"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--cap", type=int, default=24)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--prompt", default="Give two reasons why the sky looks blue.")
    args = parser.parse_args()
    if args.graph and args.device != "cuda":
        parser.error("Graph capture requires --device cuda")
    if args.cap < 1 or args.repeats < 1 or (args.pair == "tiny" and args.cap > 252):
        parser.error("Invalid cap or repetition count")
    torch.set_num_threads(1)
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    models, prefix, eos = tiny() if args.pair == "tiny" else load_pair(args.pair, args.prompt)
    models = [m.to(args.device) for m in models]
    ids = torch.tensor([prefix], device=args.device)
    if args.graph:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            result = compare(models, ids, args.cap, eos, True, args.repeats)
        stream.synchronize()
    else:
        result = compare(models, ids, args.cap, eos, False, args.repeats)
    if args.pair == "tiny":

        def draw(cache):
            return sample(
                models[0],
                prefix,
                draft=models[1],
                max_new_tokens=8,
                k=2,
                use_cache=cache,
                seed=91,
                eos_token_id=None,
            )

        result["cached_sample_trace_matches"] = draw(True) == draw(False)
        assert result["cached_sample_trace_matches"]
    print(json.dumps(dict(settings=vars(args), **result), indent=2))


if __name__ == "__main__":
    main()
