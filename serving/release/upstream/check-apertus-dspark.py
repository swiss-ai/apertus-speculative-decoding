"""Verify a native Apertus DSpark build with real frozen model snapshots."""

from __future__ import annotations

import argparse
import json

from vllm import LLM, SamplingParams


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", help="pinned local Apertus 1.5 target directory")
    parser.add_argument("drafter", help="pinned local Apertus DSpark checkpoint directory")
    parser.add_argument("--tp", type=int, choices=(1, 4), default=1)
    parser.add_argument("--k", type=int, choices=range(1, 8), default=3)
    parser.add_argument("--thinking", action="store_true")
    args = parser.parse_args()

    engine = LLM(
        model=args.target,
        model_impl="vllm",
        dtype="bfloat16",
        tensor_parallel_size=args.tp,
        max_model_len=4096,
        enable_prefix_caching=False,
        disable_log_stats=False,
        compilation_config={"pass_config": {"fuse_allreduce_rms": False}},
        speculative_config={
            "method": "dspark",
            "model": args.drafter,
            "num_speculative_tokens": args.k,
        },
    )
    results = engine.chat(
        [{"role": "user", "content": "List the first 20 multiples of 17 and explain the pattern."}],
        SamplingParams(temperature=0, top_p=1, max_tokens=256, seed=1),
        chat_template_content_format="string",
        chat_template_kwargs={"enable_thinking": args.thinking},
        use_tqdm=False,
    )
    generated = sum(len(reply.token_ids) for result in results for reply in result.outputs)
    counters = {
        suffix: sum(
            metric.value
            for metric in engine.get_metrics()
            if metric.name == f"vllm:spec_decode_num_{suffix}"
        )
        for suffix in ("drafts", "draft_tokens", "accepted_tokens")
    }
    if generated == 0 or not (0 < counters["accepted_tokens"] <= counters["draft_tokens"]):
        raise SystemExit(f"DSpark did not produce accepted proposals: {counters}")
    if counters["drafts"] <= 0:
        raise SystemExit(f"DSpark did not record any draft steps: {counters}")
    print(json.dumps({"generated_tokens": generated, **counters}, sort_keys=True))


if __name__ == "__main__":
    main()
