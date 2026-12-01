"""Build a synthetic platform campaign from the 70B Clariden sweeps (pipeline dry run).

  make-dry-run.py --output <scratch>/dry-run-campaign
  report.py --campaign-dir <scratch>/dry-run-campaign --output <scratch>/dry-run-report

NOT A MEASUREMENT. The 2026-12-01 Clariden run has one deployment per arm (plain,
k3, k7), 8 prompts per slice, C=1 and C=32. Here k5 is the geometric mean of k3
and k7, C=8 and C=128 are C=1 and C=32 scaled by the 8B load shape
(campaign.py estimate uses the same shape), and the four blocks are copies with
deterministic ±2% jitter. Every cell gets what run-window.py writes (metadata.json
with the platform keys from platform_kgrid.cell_extra, summary.json, guard.json),
plus window.json, windows.json and campaign-plan.json, so report.py runs end to
end. Write it outside results/ (the scratchpad), never commit it.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import shutil
import statistics
from pathlib import Path

import yaml

from apertus_bench import platform_kgrid as kgrid
from apertus_bench import task_speed
from apertus_bench.platform_window import index_window

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = {"plain": "plain", "k3": "k3", "k7": "k7"}


def _campaign_module():
    spec = importlib.util.spec_from_file_location("campaign_cli", HERE / "campaign.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def jitter(*key) -> float:
    digest = hashlib.sha256("/".join(map(str, key)).encode()).digest()
    return 1 + (int.from_bytes(digest[:4], "big") / 2**32 - 0.5) * 0.04


def merge(a: dict, b: dict) -> dict:
    """k5 from k3 and k7: geometric means of rates and latencies, mean acceptance."""
    out = copy.deepcopy(a)
    out["tokens"]["output_tokens_per_second"] = statistics.geometric_mean(
        [a["tokens"]["output_tokens_per_second"], b["tokens"]["output_tokens_per_second"]]
    )
    for metric in ("ttft", "tpot", "e2e"):
        for q in ("p50", "p95"):
            out["latency_ms"][metric][q] = statistics.geometric_mean(
                [a["latency_ms"][metric][q], b["latency_ms"][metric][q]]
            )
    for key in ("drafts", "draft_tokens", "accepted_tokens"):
        out["speculative_decoding"][key] = (
            a["speculative_decoding"][key] + b["speculative_decoding"][key]
        ) / 2
    spec = out["speculative_decoding"]
    spec["mean_acceptance_length"] = 1 + spec["accepted_tokens"] / spec["drafts"]
    spec["acceptance_rate"] = spec["accepted_tokens"] / spec["draft_tokens"]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sweeps", type=Path, default=ROOT / "results/70b/sweeps")
    parser.add_argument("--blocks", type=int, default=4)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to((ROOT / "results").resolve()):
        raise SystemExit("synthetic data never goes under results/")
    cli = _campaign_module()
    campaign = kgrid.load_campaign(HERE / "campaign.yaml")
    text = (HERE / "campaign.yaml").read_text().replace(kgrid.PLACEHOLDER, "dry-run")
    resolved = yaml.safe_load(text)
    resolved["platform"].update(pin_node="dry-run-node", checkpoint_annotation="")
    resolved["blocks"] = args.blocks
    suite = task_speed.load_suite(ROOT / campaign["suite"])
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    (root / "campaign.yaml").write_text(
        "# DRY RUN (make-dry-run.py): synthetic\n" + yaml.safe_dump(resolved, sort_keys=False)
    )
    shutil.copy2(ROOT / campaign["suite"], root / "suite.yaml")
    (root / "corpus-manifest.json").write_text(
        json.dumps({"corpus_sha256": campaign["corpus"]["sha256"], "dry_run": True}) + "\n"
    )
    plan = kgrid.make_plan(resolved, "k3")
    (root / "campaign-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    shape = cli.shape_8b(cli.REFERENCE_8B)
    arms = {m: cli._arm_dir(args.sweeps / name) for m, name in cli.CLARIDEN_70B.items()}
    serving = hashlib.sha256(b"dry-run serving stack").hexdigest()
    model = kgrid.served_model(resolved, "plain")
    for window in plan["windows"]:
        mode, block = window["mode"], window["block"]
        identity = {
            "pod": f"dry-run-b{block}-{mode}",
            "pod_uid": f"uid-b{block}-{mode}",
            "node": "dry-run-node",
            "image": "dry-run",
            "image_digest": "sha256:" + "0" * 64,
            "gpus": 4,
        }
        extra = kgrid.cell_extra(
            resolved,
            window,
            identity,
            serving,
            model,
            campaign["corpus"]["sha256"],
            suite["name"],
            {"revision": "dry-run", "branch": "dry-run"},
        )
        out = root / f"block-{block}" / window["arm"]
        for entry in suite["slices"]:
            label = entry["label"]
            for c in suite["concurrencies"]:
                base = 1 if c in (1, 8) else 32

                def read(m, base=base, label=label):
                    cell = arms[m] / label / label / f"c{base}"
                    return (
                        json.loads((cell / "summary.json").read_text()),
                        json.loads((cell / "metadata.json").read_text()),
                    )

                if mode == "k5":
                    (a, meta), (b, _) = read("k3"), read("k7")
                    summary = merge(a, b)
                else:
                    summary, meta = read(SOURCE[mode])
                    summary = copy.deepcopy(summary)
                ratio = shape[(mode, label)].get(c, 1.0)
                per_user = {1: 1.0, 8: ratio / 8, 32: 1.0, 128: ratio / 4}[c]
                summary["tokens"]["output_tokens_per_second"] *= ratio * jitter(
                    block, mode, label, c
                )
                summary["latency_ms"]["tpot"]["p50"] /= per_user
                requests = task_speed.requests_for(suite, c)
                summary["requests"].update(
                    attempted=requests, successful=requests, failed=0, success_rate=1.0
                )
                summary["warmup"] = {"requests": 0, "failed": 0}
                k = kgrid.MODES[mode]
                metadata = {
                    **meta,
                    "base_url": resolved["platform"]["service_url"],
                    "model": model,
                    "variant": {
                        **meta["variant"],
                        "name": window["arm"],
                        "method": "dspark" if k else "none",
                        "num_speculative_tokens": k or None,
                    },
                    "cell": {
                        **meta["cell"],
                        "concurrency": c,
                        "requests": requests,
                        "warmup_requests": 0,
                    },
                    "extra": {**extra, "separate_warmup": str(c), "dry_run": "synthetic"},
                }
                cell = out / label / label / f"c{c}"
                cell.mkdir(parents=True)
                (cell / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
                (cell / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
                (cell / "guard.json").write_text(
                    json.dumps({"valid": True, "reason": None, "dry_run": True}) + "\n"
                )
        record = {
            **{key: window[key] for key in ("index", "block", "position", "mode", "arm", "spec_k")},
            "status": "ok",
            "stop_reason": None,
            "pod": identity["pod"],
            "pod_uid": identity["pod_uid"],
            "node": identity["node"],
            "image_digest": identity["image_digest"],
            "serving_identity": serving,
            "served_model": model,
            "started": "dry-run",
            "ended": "dry-run",
            "valid_cells": len(suite["slices"]) * len(suite["concurrencies"]),
            "rejected_attempts": 0,
        }
        (out / "window.json").write_text(json.dumps(record, indent=2) + "\n")
        index_window(root, record)
    print(f"synthetic campaign in {root}: {len(plan['windows'])} windows")


if __name__ == "__main__":
    main()
