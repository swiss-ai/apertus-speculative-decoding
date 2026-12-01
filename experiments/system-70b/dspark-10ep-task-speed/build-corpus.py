"""Build the reduced task-speed corpus for the 70B DSpark e10 per-task run.

Selection rule: the task-speed suite's own hash order (task_speed.build_corpus,
seed task-speed-20261104) with prompts_per_slice set to --prompts, which equals
the first --prompts of the 32 prompts per slice that the 8B k=3/5/7 run measured
(results/8b/k-headline/controlled-20261122T172956Z). The build refuses to finish
if any slice differs from that prefix. Prompt text stays on the cluster.

  PYTHONPATH=src python3 experiments/system-70b/dspark-10ep-task-speed/build-corpus.py \
    --inputs <task-speed-input dir> --output <new dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from apertus_bench import task_speed

REPO_ROOT = Path(__file__).resolve().parents[3]
SUITE = REPO_ROOT / "experiments" / "task-speed" / "suite.yaml"
REFERENCE = (
    REPO_ROOT / "results" / "8b" / "k-headline" / "controlled-20261122T172956Z" / "corpus-manifest.json"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="the suite's source files")
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--prompts", type=int, default=8)
    args = parser.parse_args()

    suite = task_speed.load_suite(SUITE)
    suite["prompts_per_slice"] = args.prompts
    args.output.mkdir(parents=True, exist_ok=False)
    corpus = args.output / "corpus.jsonl"
    manifest = task_speed.build_corpus(suite, args.inputs, corpus)

    reference = json.loads(REFERENCE.read_text())
    for label, entry in manifest["slices"].items():
        expected = reference["slices"][label]["ids"][: args.prompts]
        if entry["ids"] != expected:
            sys.exit(f"{label}: chosen prompts are not the first {args.prompts} of the 8B run's")
    manifest["selection_rule"] = (
        f"first {args.prompts} of the suite's hash order per slice (seed {suite['seed']}), "
        "= the first prompts of the 8B k-headline run's 32"
    )
    manifest["suite_file"] = str(SUITE.relative_to(REPO_ROOT))
    manifest["reference_manifest"] = str(REFERENCE.relative_to(REPO_ROOT))
    (args.output / "corpus-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {
                "corpus": str(corpus),
                "corpus_sha256": manifest["corpus_sha256"],
                "slices": len(manifest["slices"]),
                "prompts_per_slice": args.prompts,
            }
        )
    )


if __name__ == "__main__":
    main()
