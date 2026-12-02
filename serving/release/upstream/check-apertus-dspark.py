"""Verify native Apertus DSpark text generation with real frozen snapshots."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from vllm import LLM, SamplingParams

PROMPTS = (
    ("arithmetic", "List the first 20 multiples of 17 and explain the pattern."),
    ("python", "Write a Python function that returns a new list of input values squared."),
    ("explanation", "In three short sentences, explain how to verify a file's SHA-256 checksum."),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", help="pinned local Apertus 1.5 target directory")
    parser.add_argument("drafter", help="pinned local Apertus DSpark checkpoint directory")
    parser.add_argument("--tp", type=int, choices=(1, 4), default=1)
    parser.add_argument("--k", type=int, choices=range(1, 8), default=3)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--plain", action="store_true", help="launch an independent plain control")
    parser.add_argument("--capture-dir", type=Path, help="capture the synthetic workload twice")
    args = parser.parse_args()

    speculative_config = (
        None
        if args.plain
        else {"method": "dspark", "model": args.drafter, "num_speculative_tokens": args.k}
    )
    engine = LLM(
        model=args.target,
        model_impl="vllm",
        dtype="bfloat16",
        tensor_parallel_size=args.tp,
        max_model_len=4096,
        language_model_only=True,
        enable_prefix_caching=False,
        disable_log_stats=False,
        compilation_config={"pass_config": {"fuse_allreduce_rms": False}},
        speculative_config=speculative_config,
    )
    if args.capture_dir:
        args.capture_dir.mkdir()
    repeats = 2 if args.capture_dir else 1
    prompts = PROMPTS if args.capture_dir else PROMPTS[:1]
    sampling = {"temperature": 0.0, "top_p": 1.0, "seed": 1}
    generated = 0
    for repeat in range(1, repeats + 1):
        cases = []
        for prompt_id, prompt in prompts:
            (result,) = engine.chat(
                [{"role": "user", "content": prompt}],
                SamplingParams(max_tokens=256, **sampling),
                chat_template_content_format="string",
                chat_template_kwargs={"enable_thinking": args.thinking},
                use_tqdm=False,
            )
            (reply,) = result.outputs
            generated += len(reply.token_ids)
            cases.append(
                {
                    "prompt_id": prompt_id,
                    "workload": "native-synthetic",
                    "measurement": {
                        "success": bool(reply.token_ids),
                        "output": reply.text,
                        "output_sha256": hashlib.sha256(reply.text.encode()).hexdigest(),
                        "completion_tokens": len(reply.token_ids),
                        "token_ids": list(reply.token_ids),
                        "finish_reason": reply.finish_reason,
                    },
                }
            )
        if args.capture_dir:
            capture = {
                "schema_version": 2,
                "model": args.target,
                "deployment_id": args.capture_dir.name,
                "sampling": {**sampling, "max_tokens": 256, "enable_thinking": args.thinking},
                "cases": cases,
            }
            (args.capture_dir / f"capture-{repeat}.json").write_text(
                json.dumps(capture, indent=2) + "\n"
            )

    if not generated:
        raise SystemExit("No tokens generated")
    if args.plain:
        print(json.dumps({"generated_tokens": generated}, sort_keys=True))
        return

    metrics = engine.get_metrics()
    counters = {
        suffix: sum(
            metric.value
            for metric in metrics
            if metric.name == f"vllm:spec_decode_num_{suffix}"
        )
        for suffix in ("drafts", "draft_tokens", "accepted_tokens")
    }
    positions = [
        metric.values
        for metric in metrics
        if metric.name == "vllm:spec_decode_num_accepted_tokens_per_pos"
    ]
    accepted_by_position = [sum(values) for values in zip(*positions, strict=True)]
    if not (0 < counters["accepted_tokens"] <= counters["draft_tokens"]):
        raise SystemExit(f"DSpark did not produce accepted proposals: {counters}")
    if counters["drafts"] <= 0:
        raise SystemExit(f"DSpark did not record any draft steps: {counters}")
    if (
        len(accepted_by_position) != args.k
        or sum(accepted_by_position) != counters["accepted_tokens"]
    ):
        raise SystemExit(f"Invalid DSpark per-position acceptance: {accepted_by_position}")
    print(json.dumps(
        {"generated_tokens": generated, "accepted_by_position": accepted_by_position, **counters},
        sort_keys=True,
    ))


if __name__ == "__main__":
    main()
