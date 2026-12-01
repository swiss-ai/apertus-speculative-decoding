"""Measure one window (one block, one mode) of the 70B platform k-grid campaign.

Runs in the in-cluster client pod against the model's Service (never the
gateway), after the toggle to this window's SPEC_K and the readiness gates
(README.md). pod-window.sh start builds this command; by hand:

  PYTHONPATH=/work/code/src python3 run-window.py --campaign-dir /work/live/<campaign> \
      --block 1 --mode plain --corpus /work/corpus/corpus.jsonl \
      --pod-json /work/gates/b1-plain-pod.json \
      --configmap-json /work/gates/b1-plain-configmap.json \
      --start-record /work/gates/b1-plain-start \
      --revision-file /work/code/REVISION

Cells land in <campaign-dir>/block-N/<arm>/<slice>/<slice>/c<C>/ (arm plain or
dspark-k<k>). Starting the same window again on the same pod measures only its
missing cells. Exit status: 0 window ok, 3 window incomplete (rerun to resume),
2 refused or stopped (pod not in the expected state; see the message).
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

from apertus_bench import platform_kgrid as kgrid
from apertus_bench.platform_window import WindowArgs, run_window

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def revision(args) -> tuple[str | None, str | None]:
    values = {}
    if args.revision_file and args.revision_file.exists():
        for line in args.revision_file.read_text().splitlines():
            key, _, value = line.partition("=")
            values[key.strip()] = value.strip()
    return (
        values.get("revision") or os.environ.get("PLATFORM_KGRID_REVISION"),
        values.get("branch") or os.environ.get("PLATFORM_KGRID_BRANCH"),
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--campaign-file", type=Path, default=HERE / "campaign.yaml")
    parser.add_argument("--campaign-dir", type=Path, required=True)
    parser.add_argument("--block", type=int, required=True)
    parser.add_argument("--mode", choices=list(kgrid.MODES), required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--corpus-manifest", type=Path, help="default: next to the corpus")
    parser.add_argument("--pod-json", type=Path, required=True, help="kubectl get pod -o json")
    parser.add_argument("--configmap-json", type=Path, required=True)
    parser.add_argument("--base-url", help="the model Service (default: campaign service_url)")
    parser.add_argument("--metrics-url", help="default: <base-url>/metrics")
    parser.add_argument(
        "--start-record", type=Path, help="the launcher's mode.json and verification.json (gates)"
    )
    parser.add_argument("--gpu-uuids-file", type=Path, help="nvidia-smi --query-gpu=uuid output")
    parser.add_argument("--suite", type=Path, help="default: the campaign's suite")
    parser.add_argument("--revision-file", type=Path, help="branch=/revision= lines (stage)")
    parser.add_argument("--slices", nargs="*", help="debug only: a window is ok with all cells")
    parser.add_argument("--concurrencies", nargs="*", type=int)
    parser.add_argument("--budget-minutes", type=float, help="stop starting cells after this")
    parser.add_argument(
        "--allow-out-of-order",
        action="store_true",
        help="run although earlier planned windows are not ok (recorded)",
    )
    args = parser.parse_args()
    campaign = kgrid.load_campaign(args.campaign_file)
    settings = campaign.get("window", {})
    base_url = args.base_url or campaign["platform"]["service_url"]
    rev, branch = revision(args)
    gpus = None
    if args.gpu_uuids_file:
        gpus = [
            line.strip() for line in args.gpu_uuids_file.read_text().splitlines() if line.strip()
        ]
    window = WindowArgs(
        campaign_file=args.campaign_file,
        campaign_dir=args.campaign_dir,
        block=args.block,
        mode=args.mode,
        corpus=args.corpus,
        corpus_manifest=args.corpus_manifest or args.corpus.parent / "corpus-manifest.json",
        pod_json=args.pod_json,
        configmap_json=args.configmap_json,
        base_url=base_url,
        suite=args.suite or ROOT / campaign["suite"],
        metrics_url=args.metrics_url,
        start_record=args.start_record,
        gpu_uuids=gpus,
        harness_revision=rev,
        harness_branch=branch,
        slices=args.slices,
        concurrencies=args.concurrencies,
        retries=int(settings.get("retries", 2)),
        max_consecutive_rejects=int(settings.get("max_consecutive_rejects", 6)),
        budget_minutes=args.budget_minutes,
        metrics_interval=float(settings.get("metrics_interval", 5)),
        timeout_seconds=float(settings.get("timeout_seconds", 1800)),
        allow_out_of_order=args.allow_out_of_order,
        log=lambda line: print(line, flush=True),
    )
    try:
        record = asyncio.run(run_window(window))
    except kgrid.WindowError as error:
        print(f"REFUSED/STOPPED: {error}", file=sys.stderr, flush=True)
        return 2
    return 0 if record["status"] == "ok" else 3


if __name__ == "__main__":
    sys.exit(main())
