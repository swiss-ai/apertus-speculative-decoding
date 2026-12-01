"""Report the 70B DSpark e10 per-task run: speedup and acceptance per slice and class.

  python3 experiments/system-70b/dspark-10ep-task-speed/report.py \
    --plain results/70b/sweeps/dspark-10ep-task-speed-plain-<stamp> \
    --k3 results/70b/sweeps/dspark-10ep-task-speed-k3-<stamp> \
    --k7 results/70b/sweeps/dspark-10ep-task-speed-k7-<stamp> \
    --output results/70b/task-speed/report-<date>

Speedup = DSpark output tokens/s / plain output tokens/s on the same prompts
(checked: same corpus digest and prompt IDs, success rate >= 99%). Acceptance
length = 1 + accepted / drafts, pooled over the C=1 and C=32 cells. Classes are
the suite's; class and `all` cells are geometric means over their slices.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
SUITE = REPO_ROOT / "experiments" / "task-speed" / "suite.yaml"
CLASSES = ("id", "near-id", "ood-task", "ood-language")
ARMS = ("plain", "k3", "k7")
LEVELS = (1, 32)


def arm_dir(sweep: Path) -> Path:
    dirs = [d for d in sweep.iterdir() if d.is_dir() and (d / "status.json").exists()]
    if len(dirs) != 1:
        raise SystemExit(f"{sweep}: expected one arm directory, found {[d.name for d in dirs]}")
    return dirs[0]


def cell(arm: Path, label: str, level: int) -> tuple[dict, dict] | None:
    base = arm / label / label / f"c{level}"
    if not (base / "summary.json").exists():
        return None
    return (
        json.loads((base / "summary.json").read_text()),
        json.loads((base / "metadata.json").read_text()),
    )


def geomean(values: list[float]) -> float | None:
    return statistics.geometric_mean(values) if values else None


def fmt(value: float | None, suffix: str = "x", digits: int = 2) -> str:
    return "–" if value is None else f"{value:.{digits}f}{suffix}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ARMS:
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    suite = yaml.safe_load(SUITE.read_text())
    slices = [(entry["label"], entry["class"]) for entry in suite["slices"]]
    arms = {name: arm_dir(getattr(args, name)) for name in ARMS}

    rows, problems = [], []
    for label, klass in slices:
        row = {"slice": label, "class": klass, "speedup": {}, "acceptance": {}, "latency_c1": {}}
        cells = {(a, c): cell(arms[a], label, c) for a in ARMS for c in LEVELS}
        for a in ("k3", "k7"):
            drafts = accepted = 0.0
            for c in LEVELS:
                got = cells[(a, c)]
                if got is None:
                    continue
                spec = got[0].get("speculative_decoding") or {}
                drafts += spec.get("drafts") or 0
                accepted += spec.get("accepted_tokens") or 0
            row["acceptance"][a] = 1 + accepted / drafts if drafts else None
        for c in LEVELS:
            plain = cells[("plain", c)]
            for a in ("k3", "k7"):
                draft = cells[(a, c)]
                key = f"{a}-c{c}"
                if plain is None or draft is None:
                    row["speedup"][key] = None
                    problems.append(f"{label} {key}: missing cell")
                    continue
                (ps, pm), (ds, dm) = plain, draft
                bad = []
                if pm["workload_file_sha256"] != dm["workload_file_sha256"]:
                    bad.append("corpus digest")
                if pm.get("prompt_ids") != dm.get("prompt_ids"):
                    bad.append("prompt IDs")
                if pm["cell"]["requests"] != dm["cell"]["requests"]:
                    bad.append("request count")
                for s in (ps, ds):
                    if s["requests"]["success_rate"] < 0.99:
                        bad.append("success rate < 99%")
                if bad:
                    row["speedup"][key] = None
                    problems.append(f"{label} {key}: unmatched or failed ({', '.join(bad)})")
                    continue
                row["speedup"][key] = (
                    ds["tokens"]["output_tokens_per_second"] / ps["tokens"]["output_tokens_per_second"]
                )
        for a in ARMS:
            got = cells[(a, 1)]
            if got is not None:
                lat = got[0]["latency_ms"]
                row["latency_c1"][a] = {
                    "ttft_p50": lat["ttft"]["p50"],
                    "tpot_p50": lat["tpot"]["p50"],
                    "e2e_p50": lat["e2e"]["p50"],
                    "tok_s": got[0]["tokens"]["output_tokens_per_second"],
                }
        rows.append(row)

    keys = [f"{a}-c{c}" for c in LEVELS for a in ("k3", "k7")]
    groups = {}
    for group in (*CLASSES, "all"):
        members = [r for r in rows if group == "all" or r["class"] == group]
        groups[group] = {
            "speedup": {k: geomean([r["speedup"][k] for r in members if r["speedup"][k]]) for k in keys},
            "acceptance": {
                a: statistics.mean([r["acceptance"][a] for r in members if r["acceptance"][a]] or [math.nan])
                for a in ("k3", "k7")
            },
            "slices": len(members),
            "complete": all(all(r["speedup"][k] for k in keys) for r in members),
        }

    args.output.mkdir(parents=True, exist_ok=False)
    sources = {a: str(getattr(args, a)) for a in ARMS}
    (args.output / "results.json").write_text(
        json.dumps({"sources": sources, "slices": rows, "groups": groups, "problems": problems}, indent=2)
        + "\n"
    )

    lines = [
        "# 70B DSpark e10: per-task speedups on Clariden (GH200, TP4)",
        "",
        "Drafter: 10-epoch Beverin run `opb-thinkoff-16n-alps-10epoch-20261107T134658Z` (epoch 10, "
        "global step 81,795, validation eal 5.13). Target Apertus-v1.5-70B, TP4 on one node, one arm "
        "per job. Speedup = DSpark output tokens/s ÷ plain output tokens/s on the same prompts. "
        "8 prompts per task-speed slice (the first 8 of the 8B run's 32), C=1 one pass, C=32 four "
        "passes; greedy, thinking off. Acceptance length = 1 + accepted/drafts, pooled over C=1 and "
        "C=32. One deployment per arm, so no confidence intervals.",
        "",
        "Sources: " + ", ".join(f"{a} `{Path(p).name}`" for a, p in sources.items()) + ".",
        "",
        "## By class (geometric mean over slices)",
        "",
        "| Class | C=1 k=3 | C=1 k=7 | C=32 k=3 | C=32 k=7 | Acc. length k=3 | Acc. length k=7 |",
        "|---|---|---|---|---|---|---|",
    ]
    for group, g in groups.items():
        s = g["speedup"]
        lines.append(
            f"| {group} ({g['slices']}) | {fmt(s['k3-c1'])} | {fmt(s['k7-c1'])} | {fmt(s['k3-c32'])} | "
            f"{fmt(s['k7-c32'])} | {fmt(g['acceptance']['k3'], '')} | {fmt(g['acceptance']['k7'], '')} |"
        )
    lines += [
        "",
        "## By slice",
        "",
        "| Slice | Class | Acc. k=3 | Acc. k=7 | C=1 k=3 | C=1 k=7 | C=32 k=3 | C=32 k=7 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        s = r["speedup"]
        lines.append(
            f"| {r['slice']} | {r['class']} | {fmt(r['acceptance']['k3'], '')} | "
            f"{fmt(r['acceptance']['k7'], '')} | {fmt(s['k3-c1'])} | {fmt(s['k7-c1'])} | "
            f"{fmt(s['k3-c32'])} | {fmt(s['k7-c32'])} |"
        )
    lines += [
        "",
        "## Latency at C=1 (p50, ms) and output tokens/s",
        "",
        "| Slice | TTFT plain | TTFT k=3 | TTFT k=7 | TPOT plain | TPOT k=3 | TPOT k=7 | tok/s plain | tok/s k=3 | tok/s k=7 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lat = r["latency_c1"]

        def v(a: str, k: str, d: int = 0) -> str:
            return fmt(lat[a][k], "", d) if a in lat else "–"

        lines.append(
            f"| {r['slice']} | {v('plain', 'ttft_p50')} | {v('k3', 'ttft_p50')} | {v('k7', 'ttft_p50')} | "
            f"{v('plain', 'tpot_p50', 1)} | {v('k3', 'tpot_p50', 1)} | {v('k7', 'tpot_p50', 1)} | "
            f"{v('plain', 'tok_s')} | {v('k3', 'tok_s')} | {v('k7', 'tok_s')} |"
        )
    lines += ["", f"**Problems ({len(problems)}):**", ""] + [f"- {p}" for p in problems] + [""]
    (args.output / "REPORT.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
