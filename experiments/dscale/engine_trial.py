"""Run gated, order-balanced live C8 inference through the vLLM engine API."""

import argparse
import json
from collections import deque
from itertools import permutations, takewhile, zip_longest
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from budget_sweep import WIDTH
from engine_probe import contract_eos_ids, digest, initialize_engine
from engine_profile import DCUT_WIDTHS, WORKLOADS, PrefixController, prompt_tokens, sha256
from serving_gate import load_profile

ARMS = ("candidate", "tuned_dcut", "best_fixed")


def serve(engine, ids, params, trace):
    waiting = deque(enumerate(sorted(ids, key=digest)))
    active, aliases, requests = {}, {}, []
    start = perf_counter_ns()
    while waiting or active:
        while waiting and len(active) < 8:
            index, tokens = waiting.popleft()
            key = f"request-{index:03d}"
            sent = perf_counter_ns()
            active[key] = {"prompt_sha256": digest(tokens), "sent_ns": sent, "first_ns": None}
            internal = engine.add_request(key, {"prompt_token_ids": tokens}, params)
            aliases[internal] = key
        for output in engine.step():
            key = aliases.get(output.request_id, output.request_id)
            row = active[key]
            now = perf_counter_ns()
            tokens = list(output.outputs[0].token_ids)
            if tokens and row["first_ns"] is None:
                row["first_ns"] = now
            if output.finished:
                row = active.pop(key)
                sent, first = row.pop("sent_ns"), row.pop("first_ns")
                requests.append(
                    {
                        **row,
                        "token_ids": tokens,
                        "finish_reason": output.outputs[0].finish_reason,
                        "latency_ms": (now - sent) / 1e6,
                        "ttft_ms": (first - sent) / 1e6 if first is not None else None,
                    }
                )
    if engine.has_unfinished_requests() or len(requests) != len(ids):
        raise RuntimeError("the C8 run did not finish every requested prompt")
    return requests, (perf_counter_ns() - start) / 1e9, trace["rows"]


def summarize(requests, seconds, reference):
    observed = {row["prompt_sha256"]: row for row in requests}
    if len(observed) != len(requests) or reference.keys() != observed.keys():
        raise ValueError("trial and plain reference have different prompts")
    exact = 0
    useful = 0
    agrees, compared = 0, 0
    for prompt, row in observed.items():
        tokens = row["token_ids"]
        baseline = reference[prompt]["token_ids"]
        exact += tokens == baseline and row["finish_reason"] == reference[prompt]["finish_reason"]
        common = zip(tokens, baseline, strict=False)
        useful += sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1], common))
        agrees += sum(x == y for x, y in zip_longest(tokens, baseline))
        compared += max(len(tokens), len(baseline))
    first = [row["ttft_ms"] for row in requests if row["ttft_ms"] is not None]
    return {
        "requests": len(requests),
        "seconds": seconds,
        "useful_output_tokens": useful,
        "useful_output_tokens_per_second": useful / seconds,
        "exact_prompts": exact,
        "greedy_tokens_agree": agrees,
        "greedy_tokens_compared": compared,
        "p95_latency_ms": float(np.percentile([row["latency_ms"] for row in requests], 95)),
        "p95_ttft_ms": float(np.percentile(first, 95)) if first else None,
    }


def trial(args):
    settings = json.loads(args.settings.read_text())
    gate = json.loads(args.gate.read_text())
    if (
        gate["advance_to_c8_trial"] is not True
        or sha256(args.settings) != gate["frozen_settings_sha256"]
    ):
        raise ValueError("the frozen candidate has not passed the corrected serving gate")
    if sha256(args.profile) != settings["profile_sha256"]:
        raise ValueError("trial cost profile differs from the frozen development profile")

    trace = {"width": WIDTH, "ragged": False, "rows": []}
    engine = initialize_engine(
        args.target, None if args.plain else args.head, trace, max_len=2048, max_batched=4096
    )
    import torch
    import vllm
    from vllm import SamplingParams

    torch.set_num_threads(2)
    eos = contract_eos_ids(args.contract)
    params = SamplingParams(
        temperature=0, seed=0, max_tokens=512, stop_token_ids=eos, skip_special_tokens=False
    )
    warm = SamplingParams(
        temperature=0, seed=0, max_tokens=24, stop_token_ids=eos, skip_special_tokens=False
    )
    results = {
        "deployment": args.deployment,
        "gpu": torch.cuda.get_device_name(),
        "engine": vllm.__version__,
        "gate_sha256": sha256(args.gate),
        "settings_sha256": sha256(args.settings),
        "cells": [],
    }
    order = ("plain",) if args.plain else list(permutations(ARMS))[args.deployment]
    workloads = WORKLOADS[::-1] if args.deployment % 2 else WORKLOADS
    if not args.plain:
        candidate = PrefixController(settings["candidate"], args.fit, args.projections)
        costs, _, _ = load_profile(args.profile, settings["candidate"])

    for arm in order:
        for workload in workloads:
            width, controller = WIDTH, None
            if arm == "candidate":
                width, controller = settings["width"], candidate
            elif arm == "best_fixed":
                width = settings["fixed_width"]
            elif arm == "tuned_dcut":
                width = None
                controller = PrefixController(
                    "dcut",
                    dcut_costs={
                        (live, width): costs[workload, live, width, "dcut"]
                        for live in range(1, 9)
                        for width in DCUT_WIDTHS
                    },
                )
            trace.update(width=width, controller=controller, rows=[])
            warm_ids = prompt_tokens(args.development / f"{workload}.jsonl")[:8]
            serve(engine.llm_engine, warm_ids, warm, trace)
            trace["rows"] = []
            prompts = args.confirmation / f"{workload}.jsonl"
            ids = prompt_tokens(prompts)
            requests, elapsed, steps = serve(engine.llm_engine, ids, params, trace)
            cell = args.output / f"{arm}-{workload}"
            cell.mkdir()
            with (cell / "requests.jsonl").open("x") as file:
                for row in requests:
                    file.write(json.dumps(row, allow_nan=False) + "\n")
            with (cell / "steps.jsonl").open("x") as file:
                for row in steps:
                    file.write(json.dumps(row, allow_nan=False) + "\n")
            if args.plain:
                reference = {row["prompt_sha256"]: row for row in requests}
            else:
                plain = args.reference / f"plain-{workload}" / "requests.jsonl"
                reference = {}
                with plain.open() as file:
                    for row in map(json.loads, file):
                        reference[row["prompt_sha256"]] = row
            summary = {
                "arm": arm,
                "workload": workload,
                "corpus_sha256": sha256(prompts),
                **summarize(requests, elapsed, reference),
            }
            with (cell / "summary.json").open("x") as file:
                json.dump(summary, file, indent=2, allow_nan=False)
                file.write("\n")
            results["cells"].append(summary)
    with (args.output / "summary.json").open("x") as file:
        json.dump(results, file, indent=2, allow_nan=False)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    for argument in (
        "target",
        "head",
        "development",
        "confirmation",
        "fit",
        "projections",
        "profile",
        "settings",
        "gate",
        "output",
    ):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--plain", action="store_true")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--deployment", type=int, choices=range(6), default=0)
    args = parser.parse_args()
    if not args.plain and args.reference is None:
        parser.error("paired trials require a same-engine plain reference")
    args.output.mkdir()
    trial(args)


if __name__ == "__main__":
    main()
