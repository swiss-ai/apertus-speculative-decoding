"""Check exact-head vLLM loading and executed verifier shapes on one GPU."""

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from time import perf_counter_ns


def digest(tokens):
    return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()


def install_hooks(trace):
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

    schedule = Scheduler.schedule
    update_drafts = Scheduler.update_draft_token_ids
    target_forward = Qwen3ForCausalLM.forward
    draft_propose = DFlashSpeculator.propose
    step = EngineCore.step
    post_step = EngineCore.post_step

    def traced_step(core):
        trace["step"] = {"start_ns": perf_counter_ns()}
        return step(core)

    def traced_post_step(core, executed):
        post_step(core, executed)
        row = trace.pop("step", None)
        if executed and row is not None:
            row["step_ms"] = (perf_counter_ns() - row.pop("start_ns")) / 1e6
            trace["rows"].append(row)

    def traced_schedule(scheduler, *args, **kwargs):
        result = schedule(scheduler, *args, **kwargs)
        if "step" in trace:
            trace["step"]["scheduled"] = list(result.num_scheduled_tokens.values())
            trace["step"]["prefill"] = bool(result.scheduled_new_reqs)
        return result

    def cut_drafts(scheduler, draft_tokens):
        width = trace["width"]
        requested = []
        for index, offered in enumerate(draft_tokens.draft_token_ids):
            limit = width - 1
            # All eight smoke requests are admitted together. Give adjacent
            # requests offsetting depths to distinguish ragged packing from padding.
            if trace["ragged"] and len(draft_tokens.req_ids) % 2 == 0 and 1 < width < 16:
                limit += 1 if index % 2 == 0 else -1
            draft_tokens.draft_token_ids[index] = offered[:limit]
            requested.append(len(offered))
        if "step" in trace:
            trace["step"]["offered"] = requested
        return update_drafts(scheduler, draft_tokens)

    def traced_target(model, *args, **kwargs):
        if "step" in trace:
            positions = kwargs["positions"] if "positions" in kwargs else args[1]
            trace["step"]["executed_target_tokens"] = positions.numel()
        return target_forward(model, *args, **kwargs)

    def traced_draft(speculator, *args, **kwargs):
        result = draft_propose(speculator, *args, **kwargs)
        if "step" in trace:
            trace["step"]["proposed_shape"] = list(result.shape)
        return result

    Scheduler.schedule = traced_schedule
    Scheduler.update_draft_token_ids = cut_drafts
    Qwen3ForCausalLM.forward = traced_target
    DFlashSpeculator.propose = traced_draft
    EngineCore.step = traced_step
    EngineCore.post_step = traced_post_step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--head", type=Path)
    args = parser.parse_args()

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    trace = {"width": 16, "ragged": False, "rows": []}
    install_hooks(trace)
    speculative = (
        {"method": "dflash", "model": str(args.head), "num_speculative_tokens": 15}
        if args.head
        else None
    )
    engine = LLM(
        model=str(args.target),
        speculative_config=speculative,
        dtype="bfloat16",
        tensor_parallel_size=1,
        enforce_eager=True,
        async_scheduling=False,
        enable_prefix_caching=False,
        max_model_len=1024,
        max_num_seqs=8,
        max_num_batched_tokens=2048,
        gpu_memory_utilization=0.7,
        seed=0,
    )
    tokenizer = engine.get_tokenizer()
    prompts = [
        {
            "prompt_token_ids": tokenizer.apply_chat_template(
                [{"role": "user", "content": f"Explain why {number} is an interesting number."}],
                tokenize=True,
                return_dict=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        }
        for number in range(12, 20)
    ]
    params = SamplingParams(temperature=0, seed=0, max_tokens=64, ignore_eos=True)
    settings = [(1, False), (8, True), (16, False)] if args.head else [(1, False)]
    results = []
    for width, ragged in settings:
        trace.update(width=width, ragged=ragged, rows=[])
        generated = engine.generate(prompts, params, use_tqdm=False)
        tokens = [list(x.outputs[0].token_ids) for x in generated]
        rows = trace["rows"]
        steady = [
            row
            for row in rows
            if not row["prefill"]
            and sum(row["scheduled"]) == 8 * width
            and len(row["scheduled"]) == 8
        ]
        if not steady:
            raise RuntimeError(f"did not observe an eight-request cohort at width {width}")
        if any(row.get("executed_target_tokens") != 8 * width for row in steady):
            raise RuntimeError(f"target forward did not execute all and only {8 * width} slots")
        if ragged and any(Counter(row["scheduled"]) != {7: 4, 9: 4} for row in steady):
            raise RuntimeError("width-eight verification was not ragged")
        if args.head and any(row.get("proposed_shape") != [8, 15] for row in steady):
            raise RuntimeError("DFlash did not keep drafting 15 positions per request")
        results.append(
            {
                "width": width,
                "ragged": ragged,
                "token_sha256": list(map(digest, tokens)),
                "token_counts": list(map(len, tokens)),
                "raw_steps": rows,
            }
        )

    with args.output.open("x") as stream:
        json.dump(
            {
                "engine": vllm.__version__,
                "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(),
                "target": str(args.target),
                "head": str(args.head) if args.head else None,
                "prompt_sha256": [digest(p["prompt_token_ids"]) for p in prompts],
                "measurements": results,
            },
            stream,
            indent=2,
            allow_nan=False,
        )
        stream.write("\n")


if __name__ == "__main__":
    main()
