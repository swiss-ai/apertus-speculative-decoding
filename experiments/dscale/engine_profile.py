"""Profile width-one through width-sixteen DFlash verification on live requests."""

import argparse
import json
from pathlib import Path

import numpy as np
from budget_sweep import DEPTH, WIDTH, ranked_prefixes
from engine_probe import (
    contract_eos_ids,
    digest,
    engine_identity,
    initialize_engine,
    visible_tokens,
)
from profile_audit import WORKLOADS as WORKLOADS
from profile_audit import corpus_record, runtime_record
from profile_audit import sha256 as sha256

DCUT_WIDTHS = (4, 8, 12, 16)


class PrefixController:
    """Select contiguous drafts from recent logits in scheduler admission order."""

    def __init__(self, policy, fit=None, projections=None, dcut_costs=None):
        self.policy = policy
        self.dcut_costs = dcut_costs
        if policy == "dcut":
            return

        import torch
        from predictor_study import SEEDS, VARIANTS, _load_model

        if policy in ("calibrated_confidence", "empirical"):
            with np.load(fit / "baselines.npz") as baselines:
                self.calibration = baselines["calibration_logs"], baselines["calibration_values"]
                self.empirical = baselines["empirical"]
            return

        if policy in VARIANTS:
            checkpoints = [fit / f"{policy}_seed_{seed}.pt" for seed in SEEDS]
            variant = policy
        elif policy == "archived_dscale":
            checkpoints = [fit.parent / "archived.pt"]
            variant = "dscale"
        else:
            raise ValueError(f"unknown timing policy {policy!r}")
        self.models = [_load_model(path, variant) for path in checkpoints]
        with np.load(projections) as archive:
            self.projections = tuple(
                torch.as_tensor(archive[key], device="cuda") for key in ("hidden", "vocab")
            )
        self.variant = variant

    def extract(self, keys, logits, hidden):
        import torch

        if not logits.shape[0] == hidden.shape[0] == len(keys) * DEPTH:
            raise ValueError("DFlash confidence and hidden rows do not match the full draft")
        logits = logits.reshape(len(keys), DEPTH, -1)
        if hasattr(self, "models"):
            from dvl import draft_features

            values = draft_features(logits, hidden.reshape(len(keys), DEPTH, -1), *self.projections)
        elif self.policy == "empirical":
            values = torch.empty((len(keys), 0))
        else:
            logits = logits.float()
            values = logits.amax(-1) - logits.logsumexp(-1)
        self.features = dict(zip(keys, values.cpu().numpy(), strict=True))

    def predict(self, keys, offsets):
        rows = np.stack([self.features[key] for key in keys])
        if self.policy == "empirical":
            return np.broadcast_to(self.empirical, (len(keys), DEPTH))
        if not hasattr(self, "models"):
            logs = rows.cumsum(1)
            if self.policy == "dcut":
                return logs
            return np.interp(logs, *self.calibration)

        import torch
        from predictor_study import _predict, depth_rows

        with torch.inference_mode():
            batch = depth_rows(rows, np.asarray(offsets), len(keys), self.variant)
            predictions = [_predict(batch, fitted) for fitted in self.models]
        return np.minimum.accumulate(np.mean(predictions, axis=0, dtype=np.float64), axis=1)

    def allocate(self, scores, width):
        live = len(scores)
        if self.policy != "dcut":
            return ranked_prefixes(scores, (width - 1) * live)
        ordered = np.argsort(-scores.ravel(), kind="stable")
        top = np.exp(scores.ravel()[ordered].astype(np.float64)).cumsum()
        timings = self.dcut_costs or {(live, w): 1.0 for w in DCUT_WIDTHS}
        chosen = max(DCUT_WIDTHS, key=lambda w: (live + top[(w - 1) * live - 1]) / timings[live, w])
        # During profiling the decision overhead is paid at every forced budget.
        kept = (int(width if width is not None else chosen) - 1) * live
        return np.bincount(ordered[:kept] // DEPTH, minlength=live)


def prompt_rows(file):
    with file.open() as stream:
        rows = [json.loads(line) for line in stream]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"duplicate IDs in {file}")
    return rows


def prompt_tokens(file):
    return [row["prompt_ids"] for row in prompt_rows(file)]


def resolve_times(steps):
    import torch

    torch.cuda.synchronize()
    for row in steps:
        phases = row.pop("phase_events", {})
        row["gpu_ms"] = {
            name: start.elapsed_time(stop) for name, (start, stop, _) in phases.items()
        }
        row["host_ms"] = {name: wall for name, (_, _, wall) in phases.items()}


def cost_cell(rows, live, width):
    steady = [
        row
        for row in rows
        if not row["prefill"]
        and len(row["scheduled"]) == live
        and sum(row["scheduled"]) == width * live
    ]
    if not steady:
        raise ValueError(f"no measured steady step for live={live}, width={width}")
    if any(row.get("executed_target_tokens") != live * width for row in steady):
        raise ValueError(
            "target forward executed a different number of queries than were allocated"
        )
    if any(row.get("proposed_shape") != [live, DEPTH] for row in steady):
        raise ValueError("DFlash proposal was narrower than the trained block")

    def reduce(values):
        return {"median": float(np.median(values)), "mean": float(np.mean(values))}

    return {
        "steps": len(steady),
        "total_ms": reduce([row["step_ms"] for row in steady]),
        "gpu_ms": {
            phase: reduce([row["gpu_ms"].get(phase, 0.0) for row in steady])
            for phase in sorted(set().union(*(row["gpu_ms"] for row in steady)))
        },
        "host_ms": {
            phase: reduce([row["host_ms"].get(phase, 0.0) for row in steady])
            for phase in sorted(set().union(*(row["host_ms"] for row in steady)))
        },
        "executed_target_tokens": live * width,
        "ragged_steps": sum(len(set(row["scheduled"])) > 1 for row in steady),
        "committed_tokens": sum(row["committed_tokens"] for row in steady),
        "committed_per_request_step": float(np.mean([row["committed_tokens"] for row in steady]))
        / live,
    }


def profile(args):
    trace = {"width": WIDTH, "ragged": False, "measure_phases": not args.wall_only, "rows": []}
    engine = initialize_engine(args.target, args.head, trace, max_len=2048, max_batched=4096)
    import torch
    from vllm import SamplingParams

    torch.set_num_threads(2)
    policy_names = ("uniform", "dcut")
    controllers = {"uniform": None, "dcut": PrefixController("dcut")}
    if args.candidate and args.candidate != "dcut":
        policy_names += (args.candidate,)
        controllers[args.candidate] = PrefixController(args.candidate, args.fit, args.projections)
    prompts = {workload: args.development / f"{workload}.jsonl" for workload in WORKLOADS}
    eos = contract_eos_ids(args.contract)
    params = SamplingParams(
        temperature=0,
        seed=0,
        max_tokens=args.tokens,
        ignore_eos=not args.natural_eos,
        stop_token_ids=eos if args.natural_eos else [],
        skip_special_tokens=False,
    )
    settings = [
        (workload, live, width, policy)
        for workload in WORKLOADS
        for live in range(1, 9)
        for width in range(1, WIDTH + 1)
        for policy in policy_names
    ]
    if args.archived_smoke:
        controllers["archived_dscale"] = PrefixController(
            "archived_dscale", args.fit, args.projections
        )
        settings.append((WORKLOADS[0], 8, 8, "archived_dscale"))
    # Warm the same two prompt types before collecting timings, then rotate cell
    # order reproducibly to avoid confounding budget with temperature or clock drift.
    corpus = {workload: prompt_rows(file) for workload, file in prompts.items()}
    ids = {
        workload: [row["prompt_ids"] for row in records[:8]] for workload, records in corpus.items()
    }
    for tokens in ids.values():
        if len(tokens) != 8:
            raise ValueError("need at least eight development prompts per workload")
        engine.generate([{"prompt_token_ids": row} for row in tokens], params, use_tqdm=False)
    rng = np.random.default_rng(20261210)
    metadata = {
        "runtime": runtime_record(
            args.output.parent, args.model, engine_identity(args.target, args.head)
        ),
        "candidate": args.candidate,
        "archived_smoke": args.archived_smoke,
        "profile_tokens": args.tokens,
        "ignore_eos": not args.natural_eos,
        "eos_token_ids": eos,
        "contract_sha256": sha256(args.contract),
        "phase_instrumentation": not args.wall_only,
        "enforce_eager": True,
        "max_model_len": 2048,
        "repetitions": args.repeats,
        "development": {name: corpus_record(file, corpus[name]) for name, file in prompts.items()},
        "fit_directory": str(args.fit) if args.fit else None,
        "fit_files": {
            file.name: sha256(file) for file in sorted(args.fit.glob("*")) if file.is_file()
        }
        if args.fit
        else {},
        "archived_predictor_sha256": sha256(args.fit.parent / "archived.pt")
        if args.archived_smoke or args.candidate == "archived_dscale"
        else None,
        "projection_sha256": sha256(args.projections) if args.projections else None,
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with (
        (args.output / "steps.jsonl").open("x") as raw,
        (args.output / "costs.jsonl").open("x") as costs,
    ):
        for repeat in range(args.repeats):
            for index in rng.permutation(len(settings)):
                workload, live, width, policy = settings[index]
                trace.update(width=width, rows=[], controller=controllers[policy])
                selected = sorted(ids[workload][:live], key=digest)
                batch = [{"prompt_token_ids": row} for row in selected]
                outputs = engine.generate(batch, params, use_tqdm=False)
                rows = trace["rows"]
                resolve_times(rows)
                identity = dict(
                    workload=workload, live=live, width=width, policy=policy, repeat=repeat
                )
                matched = cost_cell(rows, live, width)
                generated = [list(output.outputs[0].token_ids) for output in outputs]
                measurement = {
                    **identity,
                    **matched,
                    "prompt_sha256": list(map(digest, selected)),
                    "token_sha256": [digest(row) for row in generated],
                    "visible_token_sha256": [digest(visible_tokens(row, eos)) for row in generated],
                    "finish_reasons": [output.outputs[0].finish_reason for output in outputs],
                }
                raw.write(json.dumps({**identity, "steps": rows}, allow_nan=False) + "\n")
                costs.write(json.dumps(measurement, allow_nan=False) + "\n")
                raw.flush()
                costs.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("head", type=Path)
    parser.add_argument("development", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--candidate")
    parser.add_argument("--fit", type=Path)
    parser.add_argument("--projections", type=Path)
    parser.add_argument("--archived-smoke", action="store_true")
    parser.add_argument("--natural-eos", action="store_true")
    parser.add_argument("--wall-only", action="store_true")
    parser.add_argument("--model", choices=("4b", "8b"), required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    args.output.mkdir()
    profile(args)


if __name__ == "__main__":
    main()
