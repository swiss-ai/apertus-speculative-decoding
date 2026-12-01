"""Report the 70B DSpark e10 k-grid with the 8B k-headline tables, plus 70B vs 8B.

  report.py --run CAMPAIGN [--run CAMPAIGN ...] --output DIR

CAMPAIGN is a run-block.py campaign root (block-N/<arm>/...). The speedup tables,
intervals and validation are experiments/k-headline/report-k-headline.py's, unchanged
(analyse/render, MATCH keys, exact bootstrap over blocks). Added here: the run checks
(per block: job, node, arm order, engine start, runtime recheck) and a 70B-vs-8B
section at the same k and C against the 8B run's k-grid-results.json.
Writes k-grid-results.json, headline.csv, vs-8b.json and REPORT.md.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
REFERENCE = REPO_ROOT / "results/8b/k-headline/report-20261122/k-grid-results.json"


def _headline_module():
    path = REPO_ROOT / "experiments/k-headline/report-k-headline.py"
    spec = importlib.util.spec_from_file_location("report_k_headline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


khead = _headline_module()
task_speed = khead.task_speed


def read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def blocks(runs: list[Path]) -> dict[str, Path]:
    """report-k-headline.blocks, skipping non-block entries (e.g. a smoke's block-1.launch)."""
    found = {}
    for run in runs:
        dirs = [p for p in run.glob("block-*") if p.is_dir() and p.name[6:].isdigit()]
        for block in sorted(dirs, key=lambda p: int(p.name[6:])):
            found[f"{run.name}/{block.name}"] = block
    return found


def run_checks(found: dict[str, Path]) -> list[dict]:
    """Per block: job, node, arm order, arm status and engine start, runtime recheck."""
    checks = []
    for name, block in found.items():
        provenance = read_json(block / "provenance.json") or {}
        statuses = read_json(block / "block-status.json") or []
        recheck = read_json(block / "runtime-recheck.json")
        checks.append(
            {
                "block": name,
                "job": provenance.get("slurm_job_id"),
                "node": provenance.get("node"),
                "revision": provenance.get("revision"),
                "arm_order": provenance.get("arm_order"),
                "arms": [
                    {
                        "arm": s.get("arm"),
                        "status": s.get("status"),
                        "ready_seconds": s.get("ready_seconds"),
                        "started": s.get("started"),
                        "finished": s.get("finished"),
                    }
                    for s in statuses
                ],
                "runtime_recheck": None if recheck is None else recheck["passed"],
            }
        )
    return checks


def compare(suite, result: dict, reference: dict) -> dict:
    """70B and 8B at the same group, k and C; per slice, the 70B/8B speedup ratio."""
    ref_groups = {(g["group"], g["concurrency"]): g for g in reference["groups"]}
    groups = []
    for g in result["groups"]:
        ref = ref_groups.get((g["group"], g["concurrency"]))
        for k, stats in g["k"].items():
            other = (ref or {}).get("k", {}).get(k)
            if not stats or not other:
                continue
            groups.append(
                {
                    "group": g["group"],
                    "concurrency": g["concurrency"],
                    "k": int(k),
                    "slices_70b": stats["slices"],
                    "slices_8b": other["slices"],
                    "speedup_70b": stats["speedup"],
                    "ci_70b": stats["bootstrap_95"],
                    "speedup_8b": other["speedup"],
                    "ci_8b": other["bootstrap_95"],
                    "ratio": stats["speedup"] / other["speedup"],
                    "acceptance_length_70b": stats["acceptance_length"],
                    "acceptance_length_8b": other["acceptance_length"],
                    "plain_tokens_s_70b": stats["plain_tokens_s"],
                    "plain_tokens_s_8b": other["plain_tokens_s"],
                    "dspark_tokens_s_70b": stats["dspark_tokens_s"],
                    "dspark_tokens_s_8b": other["dspark_tokens_s"],
                    "plain_tpot_p50_ms_70b": stats["plain_tpot_p50_ms"],
                    "plain_tpot_p50_ms_8b": other["plain_tpot_p50_ms"],
                }
            )
    slices = []
    for k in result["ks"]:
        ours = {(r["slice"], r["concurrency"]): r for r in result["per_k"][str(k)]["rows"]}
        theirs = {
            (r["slice"], r["concurrency"]): r
            for r in reference["per_k"].get(str(k), {}).get("rows", [])
        }
        for key, row in ours.items():
            ref = theirs.get(key)
            if ref is None:
                continue
            slices.append(
                {
                    "slice": key[0],
                    "class": row["class"],
                    "concurrency": key[1],
                    "k": k,
                    "speedup_70b": row["speedup_geomean"],
                    "speedup_8b": ref["speedup_geomean"],
                    "ratio": row["speedup_geomean"] / ref["speedup_geomean"],
                    "acceptance_length_70b": row["acceptance_length"],
                    "acceptance_length_8b": ref["acceptance_length"],
                }
            )
    return {"reference": str(REFERENCE), "groups": groups, "slices": slices}


def interval_text(ci) -> str:
    return "" if not ci else f" [{ci[0]:.2f}, {ci[1]:.2f}]"


def render_compare(suite, result: dict, vs: dict) -> list[str]:
    ks, cs = result["ks"], suite["concurrencies"]
    by = {(g["group"], g["k"], g["concurrency"]): g for g in vs["groups"]}
    lines = [
        "## 70B vs 8B at the same k and C",
        "",
        "8B: `results/8b/k-headline/report-20261122` (Apertus-v1.5-8B, TP1 on one GH200 GPU, "
        "same corpus, engine flags, image, overlays and DSpark recipe). 70B: TP4 on one "
        "4-GPU node, so the same C is a quarter of the per-GPU load of the 8B. Cells: "
        "8B speedup → 70B speedup [70B 95% interval over blocks].",
        "",
        "| Group | k | " + " | ".join(f"C={c}" for c in cs) + " | Acc. length 8B → 70B |",
        "|---" * (len(cs) + 3) + "|",
    ]
    for group in khead.GROUPS:
        for k in ks:
            cells, length = [], "–"
            for c in cs:
                g = by.get((group, k, c))
                if g is None:
                    cells.append("–")
                    continue
                partial = (
                    f" ({g['slices_70b']}/{g['slices_8b']} slices)"
                    if g["slices_70b"] != g["slices_8b"]
                    else ""
                )
                cells.append(
                    f"{g['speedup_8b']:.2f}x → {g['speedup_70b']:.2f}x"
                    f"{interval_text(g['ci_70b'])}{partial}"
                )
                if length == "–" and g["acceptance_length_8b"] and g["acceptance_length_70b"]:
                    # As the 8B table: the group's acceptance length at the first C.
                    length = f"{g['acceptance_length_8b']:.2f} → {g['acceptance_length_70b']:.2f}"
            if any(cell != "–" for cell in cells):
                lines.append(f"| {group} | {k} | " + " | ".join(cells) + f" | {length} |")
    lines += [
        "",
        "### Throughput behind the ratios (output tok/s, geomean over slices of the "
        "per-slice median block; all slices)",
        "",
        "| C | plain 8B | plain 70B | " + " | ".join(f"k={k} 8B | k={k} 70B" for k in ks) + " |",
        "|---" * (3 + 2 * len(ks)) + "|",
    ]
    for c in cs:
        first = next((by[("all", k, c)] for k in ks if ("all", k, c) in by), None)
        if first is None:
            continue
        row = [f"| {c}", f"{first['plain_tokens_s_8b']:.0f}", f"{first['plain_tokens_s_70b']:.0f}"]
        for k in ks:
            g = by.get(("all", k, c))
            row += (
                [f"{g['dspark_tokens_s_8b']:.0f}", f"{g['dspark_tokens_s_70b']:.0f}"]
                if g
                else ["–", "–"]
            )
        lines.append(" | ".join(row) + " |")
    rows = {(s["slice"], s["concurrency"], s["k"]): s for s in vs["slices"]}
    lines += [
        "",
        "### Per slice: 70B speedup ÷ 8B speedup",
        "",
        "| Slice | Class | " + " | ".join(f"C={c} k={k}" for c in cs for k in ks) + " |",
        "|---" * (len(cs) * len(ks) + 2) + "|",
    ]
    for entry in suite["slices"]:
        values = []
        for c in cs:
            for k in ks:
                s = rows.get((entry["label"], c, k))
                values.append("–" if s is None else f"{s['ratio']:.2f}")
        lines.append(f"| {entry['label']} | {entry['class']} | " + " | ".join(values) + " |")
    lines += [
        "",
        "### Per slice: acceptance length 8B → 70B (mean over C)",
        "",
        "| Slice | " + " | ".join(f"k={k}" for k in ks) + " |",
        "|---" * (len(ks) + 1) + "|",
    ]
    for entry in suite["slices"]:
        values = []
        for k in ks:
            pairs = [
                (s["acceptance_length_8b"], s["acceptance_length_70b"])
                for c in cs
                if (s := rows.get((entry["label"], c, k)))
                and s["acceptance_length_8b"]
                and s["acceptance_length_70b"]
            ]
            values.append(
                "–"
                if not pairs
                else f"{statistics.fmean(a for a, _ in pairs):.2f} → "
                f"{statistics.fmean(b for _, b in pairs):.2f}"
            )
        lines.append(f"| {entry['label']} | " + " | ".join(values) + " |")
    lines.append("")
    return lines


def render_checks(checks: list[dict]) -> list[str]:
    lines = [
        "## Run checks",
        "",
        "| Block | Job | Node | Arm order | Arm status | Engine start (s) | Runtime recheck |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in checks:
        statuses = ", ".join(f"{a['arm']} {a['status']}" for a in c["arms"]) or "–"
        ready = ", ".join(
            f"{a['ready_seconds']:.0f}" if a["ready_seconds"] else "–" for a in c["arms"]
        )
        order = " → ".join(c["arm_order"] or []) or "–"
        recheck = {True: "passed", False: "FAILED", None: "missing"}[c["runtime_recheck"]]
        lines.append(
            f"| {c['block']} | {c['job']} | {c['node']} | {order} | {statuses} | {ready} "
            f"| {recheck} |"
        )
    lines.append("")
    return lines


def render(suite, result: dict, checks: list[dict], vs: dict | None) -> str:
    body = khead.render(suite, result)
    body = body[body.index("Blocks:") :]
    revisions = sorted({c["revision"] for c in checks if c["revision"]})
    intro = [
        "# 70B DSpark e10 at k = " + ", ".join(map(str, result["ks"])) + ": controlled speedups",
        "",
        "Apertus-v1.5-70B with the 10-epoch DSpark drafter (Beverin run "
        "`opb-thinkoff-16n-alps-10epoch-20261107T134658Z`, epoch 10, global step 81,795), "
        "in the design of the 8B k-headline run (`results/8b/k-headline/report-20261122`): "
        "TP4 bf16 on one 4-GPU GH200 node per block, max-model-len 32768, gpu-mem 0.8, "
        "max-num-batched-tokens 16384, max-num-seqs 256, no prefix caching, the production "
        "chat template, the production 8B pod's image and four DSpark overlays. Every "
        "block runs plain and each k on the same node, one fresh engine after the other, "
        "in the 8B run's rotated order. Speedup = DSpark output tokens/s ÷ plain output "
        "tokens/s on the same prompts; groups are geometric means of their slices with "
        "the exact bootstrap 95% interval over blocks. Greedy, thinking off, natural EOS "
        "at each source's output cap, "
        f"{suite['prompts_per_slice']} prompts per slice, whole passes per level.",
        "",
        f"Source revision(s): {', '.join(revisions) or '–'}.",
        "",
        "",
    ]
    text = "\n".join(intro) + body
    text += "\n" + "\n".join(render_checks(checks))
    if vs is not None:
        text += "\n" + "\n".join(render_compare(suite, result, vs))
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite", type=Path, default=REPO_ROOT / "experiments/task-speed/suite.yaml"
    )
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    suite = task_speed.load_suite(args.suite)
    found = blocks(args.run)
    result = khead.analyse(suite, found)
    checks = run_checks(found)
    reference = read_json(args.reference)
    vs = compare(suite, result, reference) if reference else None
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "k-grid-results.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.output / "run-checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    if vs is not None:
        (args.output / "vs-8b.json").write_text(json.dumps(vs, indent=2) + "\n")
    (args.output / "REPORT.md").write_text(render(suite, result, checks, vs))
    khead.write_headline(args.output / "headline.csv", suite, result)
    print(
        json.dumps(
            {
                k: {
                    "rows": len(d["rows"]),
                    "missing": len(d["missing"]),
                    "rejected": len(d["rejected"]),
                }
                for k, d in result["per_k"].items()
            }  # fmt: skip
        )
    )


if __name__ == "__main__":
    main()
