"""Collect full-width labels from separate greedy vLLM reference trajectories."""

import argparse
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import torch
from apertus_eagle.contract import load_contract, target_identity
from capture import capture_steps, load_capture_runtime
from dvl import DEPTH, FEATURES, WIDTH
from freeze_prompts import (
    MAX_TOKENS,
    MODELS,
    SPLIT_COUNTS,
    WORKLOADS,
    read_jsonl,
    token_digest,
    write_jsonl,
)

CONTEXT = {"4b": 40960, "8b": 32768}


def load_projection(path, teacher, device):
    vocab, hidden = teacher.get_output_embeddings().weight.shape
    matrices = []
    with np.load(path, allow_pickle=False) as data:
        for name, dim, width in (("hidden", hidden, 64), ("vocab", vocab, 32)):
            matrix = data[name]
            if matrix.shape != (dim, width) or matrix.dtype != np.float32:
                raise ValueError(f"archived {name} projection shape or dtype differs")
            matrices.append(torch.from_numpy(matrix).to(device))
    return tuple(matrices)


def reference_cases(args, contract, frozen, prompts):
    trajectory = json.loads(args.trajectory.read_text())
    engine = {
        "tensor_parallel_size": 1,
        "max_num_seqs": 1,
        "prefix_caching": False,
        "max_model_len": CONTEXT[args.model],
        "gpu_memory_utilization": 0.85,
    }
    if (
        trajectory["mode"] != "plain"
        or trajectory["head"] is not None
        or trajectory["ignore_eos"]
        or trajectory["engine"] != engine
        or trajectory["target"] != target_identity(contract)
        or Path(trajectory["prompts"]) != args.prompts
    ):
        raise ValueError("reference trajectory engine settings differ from the frozen protocol")
    cases = trajectory["cases"]
    expected = SPLIT_COUNTS[args.split]
    if len(prompts) != expected or len(cases) != expected:
        raise ValueError("reference prompt set is incomplete")
    keys = frozen["splits"][args.split][args.model][args.workload]
    tasks = frozen["task_ids"][args.split][args.workload]
    if len(set(keys)) != expected or len(set(tasks)) != expected:
        raise ValueError("duplicate task or rendering in the frozen split")
    for row, case, key, task in zip(prompts, cases, keys, tasks, strict=True):
        prompt = row["prompt_ids"]
        if (
            row["id"] != case["id"]
            or row["id"] != task
            or row["workload"] != args.workload
            or token_digest(prompt) != key
            or case["prompt_ids_sha256"] != key
            or row["chat_template_kwargs"] != {"enable_thinking": False}
            or len(prompt) != case["prompt_tokens"]
            or row["max_tokens"] != MAX_TOKENS
            or case["max_tokens"] != MAX_TOKENS
        ):
            raise ValueError(f"reference prompt differs from the frozen split: {task}")
        continuation = case["token_ids"]
        finish = case["finish_reason"]
        if (
            not 0 <= len(continuation) <= MAX_TOKENS
            or finish not in {"length", "stop"}
            or (finish == "length" and len(continuation) != MAX_TOKENS)
        ):
            raise ValueError(f"incomplete reference continuation: {task}")
        yield task, key, prompt, continuation


def verify_trace(trace, total):
    features, labels, offsets, stable = (
        trace[name] for name in ("features", "labels", "offsets", "hf_stable")
    )
    if (
        features.shape != (len(labels), FEATURES - 25)
        or features.dtype != np.float32
        or not np.isfinite(features).all()
        or labels.dtype != np.int16
        or np.any((labels < 0) | (labels > DEPTH))
        or offsets.dtype != np.int32
        or offsets.shape != labels.shape
        or stable.dtype != np.bool_
        or stable.shape != labels.shape
        or not 0 <= trace["target_agree"] <= trace["target_compared"] == total
    ):
        raise ValueError("malformed full-width capture")
    if len(labels):
        if (
            offsets[0] != 0
            or not np.array_equal(np.diff(offsets), 1 + labels[:-1])
            or offsets[-1] + WIDTH > total
            or offsets[-1] + 1 + labels[-1] + WIDTH <= total
        ):
            raise ValueError("broken full-width trajectory")
    elif total >= WIDTH:
        raise ValueError("eligible output is missing its full-width rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("workload", choices=WORKLOADS)
    parser.add_argument("split", choices=SPLIT_COUNTS)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("head", type=Path)
    parser.add_argument("projection", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reuse", type=Path)
    args = parser.parse_args()
    frozen = json.loads(args.manifest.read_text())
    prompts = read_jsonl(args.prompts)
    contract = load_contract(f"targets/qwen3-{args.model}/contract.json")
    cases = list(reference_cases(args, contract, frozen, prompts))
    args.output.mkdir()
    device = "cuda:0"
    teacher, drafter, capture = load_capture_runtime(contract, args.head, device)
    projection = load_projection(args.projection, teacher, device)
    eligibility = []
    reused = []
    for task, key, prompt, continuation in cases:
        filename = f"trace-{key}.npz"
        old_trace = args.reuse / filename if args.reuse else None
        if old_trace is not None and old_trace.is_file():
            try:
                with np.load(old_trace, allow_pickle=False) as saved:
                    trace = {name: saved[name] for name in saved.files}
                verify_trace(trace, len(continuation))
            except (OSError, EOFError, KeyError, ValueError, zipfile.BadZipFile):
                old_trace = None
            else:
                shutil.copyfile(old_trace, args.output / filename)
                reused.append({"task_id": task, "rendered_sha256": key, "source": str(old_trace)})
        if old_trace is None or not old_trace.is_file():
            ids = torch.tensor(prompt + continuation, device=device)
            trace = capture_steps(ids, len(prompt), teacher, drafter, capture, projection)
            verify_trace(trace, len(continuation))
            with (args.output / filename).open("xb") as out:
                np.savez_compressed(out, **trace)
        eligibility.append(
            {
                "task_id": task,
                "rendered_sha256": key,
                "eligible": bool(len(trace["labels"])),
                "eligible_steps": len(trace["labels"]),
                "stable_steps": int(trace["hf_stable"].sum()),
                "generated_tokens": int(trace["target_compared"]),
                "teacher_agree_tokens": int(trace["target_agree"]),
            }
        )
    write_jsonl(args.output / "eligibility.jsonl", eligibility)
    if reused:
        write_jsonl(args.output / "reused-traces.jsonl", reused)


if __name__ == "__main__":
    main()
