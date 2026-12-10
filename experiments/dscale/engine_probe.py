"""Check exact-head vLLM loading and executed verifier shapes on one GPU."""

import argparse
import hashlib
import json
import os
from collections import Counter
from functools import wraps
from pathlib import Path
from time import perf_counter_ns


def digest(tokens):
    return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()


def eos_token_ids(target, tokenizer):
    config = target / "generation_config.json"
    eos = tokenizer.eos_token_id
    if config.exists():
        eos = json.loads(config.read_text()).get("eos_token_id", eos)
    return eos if isinstance(eos, list) else [eos]


def contract_eos_ids(path):
    return json.loads(path.read_text())["target"]["tokens"]["generation_eos_token_id"]


def engine_identity(target, head):
    import torch
    import vllm

    properties = torch.cuda.get_device_properties(0)
    return {
        "engine": vllm.__version__,
        "torch": torch.__version__,
        "gpu": properties.name,
        "gpu_uuid": str(getattr(properties, "uuid", "") or ""),
        "target": str(target),
        "head": str(head) if head else None,
        "step_gpu_ids": os.environ.get("SLURM_STEP_GPUS"),
    }


def visible_tokens(tokens, eos_ids):
    """Keep the first stop token to verify equal termination."""
    end = next((index for index, token in enumerate(tokens, 1) if token in eos_ids), len(tokens))
    return tokens[:end]


def install_hooks(trace):
    import torch
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
    from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

    schedule = Scheduler.schedule
    update_drafts = Scheduler.update_draft_token_ids
    target_forward = Qwen3ForCausalLM.forward
    target_logits = Qwen3ForCausalLM.compute_logits
    draft_propose = DFlashSpeculator.propose
    draft_logits = DFlashQwen3ForCausalLM.compute_logits
    pack_inputs = GPUModelRunner.prepare_inputs
    pack_attention = GPUModelRunner.prepare_attn
    step = EngineCore.step
    post_step = EngineCore.post_step

    def measure(phase, operation, *args, **kwargs):
        row = trace.get("step")
        if row is None or not trace.get("measure_phases"):
            return operation(*args, **kwargs)
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        before = perf_counter_ns()
        start.record()
        result = operation(*args, **kwargs)
        stop.record()
        row.setdefault("phase_events", {})[phase] = (
            start,
            stop,
            (perf_counter_ns() - before) / 1e6,
        )
        return result

    @wraps(step)
    def traced_step(core):
        trace["step"] = {"start_ns": perf_counter_ns()}
        outputs, executed = step(core)
        trace["step"]["committed_tokens"] = sum(
            len(output.new_token_ids) for client in outputs.values() for output in client.outputs
        )
        return outputs, executed

    @wraps(post_step)
    def traced_post_step(core, model_executed):
        post_step(core, model_executed)
        row = trace.pop("step", None)
        if model_executed and row is not None:
            row["step_ms"] = (perf_counter_ns() - row.pop("start_ns")) / 1e6
            trace["rows"].append(row)

    @wraps(schedule)
    def traced_schedule(scheduler, *args, **kwargs):
        result = schedule(scheduler, *args, **kwargs)
        if "step" in trace:
            trace["step"]["scheduled"] = list(result.num_scheduled_tokens.values())
            trace["step"]["prefill"] = bool(result.scheduled_new_reqs)
        return result

    @wraps(update_drafts)
    def cut_drafts(scheduler, draft_tokens):
        width = trace["width"]
        controller = trace.get("controller")
        if controller is not None:
            indices = {key: idx for idx, key in enumerate(draft_tokens.req_ids)}
            ready = [
                request
                for request in scheduler.running
                if not request.is_prefill_chunk
                and not request.is_finished()
                and request.request_id in indices
            ]
            if ready:
                request_ids = [request.request_id for request in ready]
                offsets = [request.num_output_tokens - 1 for request in ready]
                estimates = measure("predict", controller.predict, request_ids, offsets)
                depths = measure("allocate", controller.allocate, estimates, width)
                for key, depth in zip(request_ids, depths, strict=True):
                    idx = indices[key]
                    draft_tokens.draft_token_ids[idx] = draft_tokens.draft_token_ids[idx][:depth]
            return update_drafts(scheduler, draft_tokens)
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

    @wraps(target_forward)
    def traced_target(model, *args, **kwargs):
        if "step" in trace:
            positions = kwargs["positions"] if "positions" in kwargs else args[1]
            trace["step"]["executed_target_tokens"] = positions.numel()
        return measure("target_forward", target_forward, model, *args, **kwargs)

    @wraps(target_logits)
    def traced_target_logits(model, *args, **kwargs):
        return measure("target_logits", target_logits, model, *args, **kwargs)

    @wraps(draft_logits)
    def traced_draft_logits(model, hidden_states):
        logits = draft_logits(model, hidden_states)
        controller = trace.get("controller")
        if trace.get("draft_req_ids") and controller is not None:
            measure("feature", controller.extract, trace["draft_req_ids"], logits, hidden_states)
        return logits

    @wraps(draft_propose)
    def traced_draft(speculator, *args, **kwargs):
        input_batch = args[0] if args else kwargs["input_batch"]
        trace["draft_req_ids"] = input_batch.req_ids if "step" in trace else None
        try:
            result = measure("proposal", draft_propose, speculator, *args, **kwargs)
        finally:
            trace.pop("draft_req_ids", None)
        if "step" in trace:
            trace["step"]["proposed_shape"] = list(result.shape)
        return result

    @wraps(pack_inputs)
    def traced_pack_inputs(runner, *args, **kwargs):
        batch = measure("pack_inputs", pack_inputs, runner, *args, **kwargs)
        if "step" in trace:
            trace["step"]["prefill"] = bool(batch.is_prefilling_np.any())
        return batch

    @wraps(pack_attention)
    def traced_pack_attention(runner, *args, **kwargs):
        return measure("pack_attention", pack_attention, runner, *args, **kwargs)

    Scheduler.schedule = traced_schedule
    Scheduler.update_draft_token_ids = cut_drafts
    Qwen3ForCausalLM.forward = traced_target
    Qwen3ForCausalLM.compute_logits = traced_target_logits
    DFlashSpeculator.propose = traced_draft
    DFlashQwen3ForCausalLM.compute_logits = traced_draft_logits
    GPUModelRunner.prepare_inputs = traced_pack_inputs
    GPUModelRunner.prepare_attn = traced_pack_attention
    EngineCore.step = traced_step
    EngineCore.post_step = traced_post_step


def initialize_engine(target, head, trace, *, max_len, max_batched):
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    from vllm import LLM

    install_hooks(trace)
    speculative = (
        {"method": "dflash", "model": str(head), "num_speculative_tokens": 15} if head else None
    )
    return LLM(
        model=str(target),
        speculative_config=speculative,
        dtype="bfloat16",
        tensor_parallel_size=1,
        enforce_eager=True,
        async_scheduling=False,
        enable_prefix_caching=False,
        max_model_len=max_len,
        max_num_seqs=8,
        max_num_batched_tokens=max_batched,
        gpu_memory_utilization=0.7,
        kv_cache_memory_bytes=4 * 1024**3,
        seed=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--head", type=Path)
    parser.add_argument("--trace-tokens", action="store_true")
    parser.add_argument("--contract", type=Path)
    args = parser.parse_args()

    trace = {"width": 16, "ragged": False, "rows": []}
    engine = initialize_engine(args.target, args.head, trace, max_len=1024, max_batched=2048)
    from vllm import SamplingParams

    tokenizer = engine.get_tokenizer()
    eos = (
        contract_eos_ids(args.contract) if args.contract else eos_token_ids(args.target, tokenizer)
    )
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
    params = SamplingParams(
        temperature=0, seed=0, max_tokens=64, ignore_eos=True, skip_special_tokens=False
    )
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
                "visible_token_sha256": [digest(visible_tokens(row, eos)) for row in tokens],
                "token_counts": list(map(len, tokens)),
                "raw_steps": rows,
            }
        )
        if args.trace_tokens:
            results[-1]["token_ids"] = tokens

    with args.output.open("x") as stream:
        json.dump(
            {
                **engine_identity(args.target, args.head),
                "eos_token_ids": eos,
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
