"""Report the 70B platform k-grid: the k-headline tables, the windows, and the 8B.

  report.py --campaign-dir results/70b/platform-kgrid/<campaign> \
      --output results/70b/platform-kgrid/report-<date> \
      [--generator experiments/k-headline/report-k-headline.py] \
      [--reference-8b results/8b/k-headline/report-20261122/k-grid-results.json]

The tables come from the shared k-headline generator (its analyse, render and
write_headline), unchanged: the same pairing keys, cell validation, bootstrap
over blocks and 3% tie rule as the 8B report. This wrapper only
1. hands it the campaign's complete blocks, after checking every cell passed its
   traffic guard (with --include-incomplete, also partial blocks; their missing
   cells are listed by the generator);
2. replaces the generator's engine paragraph with the platform's;
3. appends the window record (pods, nodes, images, plain-throughput drift) and
   the 70B ÷ 8B comparison at the same k and C.
Writes k-grid-results.json, headline.csv, comparison-8b.json and REPORT.md.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
from pathlib import Path

from apertus_bench import platform_kgrid as kgrid
from apertus_bench import task_speed

ROOT = Path(__file__).resolve().parents[3]
GENERATOR = ROOT / "experiments/k-headline/report-k-headline.py"
REFERENCE_8B = ROOT / "results/8b/k-headline/report-20261122/k-grid-results.json"
GROUPS = ("all", "id", "near-id", "ood-task", "ood-language")


def load_generator(path: Path):
    spec = importlib.util.spec_from_file_location("k_headline_generator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("analyse", "render", "write_headline"):
        if not hasattr(module, name):
            raise SystemExit(f"{path} has no {name}(); pass the shared generator with --generator")
    return module


def select_blocks(root: Path, suite: dict, include_incomplete: bool) -> tuple[dict, list, dict]:
    plan = json.loads((root / "campaign-plan.json").read_text())
    status = kgrid.campaign_status(root, plan, suite)
    blocks = sorted({w["block"] for w in plan["windows"]})
    chosen = [b for b in blocks if include_incomplete or b in status["complete_blocks"]]
    excluded = [b for b in blocks if b not in chosen]
    unguarded = []
    for block in chosen:
        for mode in kgrid.MODES:
            arm_dir = root / f"block-{block}" / kgrid.arm_name(mode)
            for entry in suite["slices"]:
                for c in suite["concurrencies"]:
                    cell = arm_dir / entry["label"] / entry["label"] / f"c{c}"
                    if (cell / "summary.json").exists() and not kgrid.cell_valid(cell):
                        unguarded.append(str(cell.relative_to(root)))
    if unguarded:
        raise SystemExit(
            f"{len(unguarded)} cells without a valid guard (rerun their windows): {unguarded[:5]}"
        )
    found = {f"{root.name}/block-{b}": root / f"block-{b}" for b in chosen}
    return found, excluded, status


def retitle(markdown: str, title: str, description: str) -> str:
    """Swap the generator's first heading and its first paragraph (the 8B engine)."""
    lines = markdown.split("\n")
    if not lines[0].startswith("# "):
        raise ValueError("generator output does not start with a title")
    end = lines.index("", 2)  # the paragraph runs from line 2 to the next blank line
    return "\n".join([f"# {title}", "", description, *lines[end:]])


def description(campaign: dict, windows: list[dict]) -> str:
    e, t = campaign["engine"], campaign["target"]
    nodes = sorted({w.get("node") for w in windows if w.get("node")})
    images = sorted({(w.get("image_digest") or "")[:19] for w in windows if w.get("image_digest")})
    return (
        f"Platform engine ({t['model'].split('/')[-1]}, TP{t['tensor_parallel_size']} bf16, "
        f"max-model-len {e['max_model_len']}, gpu-mem {e['gpu_memory_utilization']}, "
        f"max-num-batched-tokens {e['max_num_batched_tokens']}, max-num-seqs {e['max_num_seqs']}, "
        f"{'prefix caching on' if e['enable_prefix_caching'] else 'no prefix caching'}; the "
        f"dedicated Breithorn measurement Deployment, off the gateway, image "
        f"{', '.join(images) or 'see windows'}, node "
        f"{', '.join(nodes) or 'see windows'}) with the DSpark e10 head (checkpoint sha256 "
        f"{campaign['drafter']['checkpoint_sha256'][:12]}…). Every block measures plain, k=3, "
        "k=5 and k=7 as four windows of the deployed pod, one after the other on one node; the "
        "draft length is the ConfigMap key SPEC_K, every window starts on a freshly started pod, "
        "and the order within blocks is a Williams square. Requests go in-cluster straight to "
        "the Service; a cell with any other traffic is rejected and remeasured. Speedup = DSpark "
        "output tokens/s ÷ plain output tokens/s on the same prompts; groups are geometric means "
        "of their slices with the exact bootstrap 95% interval over blocks. Greedy, thinking off, "
        "natural EOS at each source's output cap, 32 prompts per slice, whole passes per level."
    )


def window_throughput(arm_dir: Path, suite: dict, concurrency: int) -> float | None:
    rates = []
    for entry in suite["slices"]:
        summary = arm_dir / entry["label"] / entry["label"] / f"c{concurrency}" / "summary.json"
        if summary.exists():
            rates.append(json.loads(summary.read_text())["tokens"]["output_tokens_per_second"])
    return statistics.geometric_mean(rates) if len(rates) == len(suite["slices"]) else None


def windows_section(root: Path, status: dict, suite: dict, excluded: list) -> list[str]:
    cs = suite["concurrencies"]
    lines = [
        "## Windows",
        "",
        "Output tok/s: geometric mean over the 28 slices of the window (compare a mode's four "
        "blocks to see drift between windows).",
        "",
        "| # | Block | Pos | Mode | Status | Pod | Node | Image | Valid cells "
        "| Rejected attempts | "
        + " | ".join(f"tok/s C={c}" for c in (cs[0], cs[-1]))
        + " | Started | Ended |",
        "|---" * 14 + "|",
    ]
    records = {}
    index = root / "windows.json"
    if index.exists():
        records = {(w["block"], w["arm"]): w for w in json.loads(index.read_text())}
    for w in status["windows"]:
        arm_dir = root / f"block-{w['block']}" / w["arm"]
        rec = records.get((w["block"], w["arm"]), {})
        rates = [window_throughput(arm_dir, suite, c) for c in (cs[0], cs[-1])]
        lines.append(
            f"| {w['index']} | {w['block']} | {w['position']} | {w['mode']} | {w['status']} | "
            f"{rec.get('pod', '–')} | {w.get('node') or '–'} | "
            f"{(rec.get('image_digest') or '–')[:19]} | {w['valid_cells']}/{w.get('cells', '–')} | "
            f"{w.get('rejected_attempts', 0)} | "
            + " | ".join("–" if r is None else f"{r:.0f}" for r in rates)
            + f" | {w.get('started') or '–'} | {w.get('ended') or '–'} |"
        )
    if excluded:
        lines += ["", f"Excluded incomplete blocks: {', '.join(map(str, excluded))}."]
    return lines + [""]


def compare_8b(result: dict, reference: dict) -> dict:
    ours = {(g["group"], g["concurrency"]): g for g in result["groups"]}
    theirs = {(g["group"], g["concurrency"]): g for g in reference["groups"]}
    rows = []
    for (group, c), g in ours.items():
        ref = theirs.get((group, c))
        for k, stats in g["k"].items():
            other = ref and ref["k"].get(k)
            if not stats:
                continue
            rows.append(
                {
                    "group": group,
                    "concurrency": c,
                    "k": int(k),
                    "speedup_70b": stats["speedup"],
                    "ci_70b": stats["bootstrap_95"],
                    "speedup_8b": other and other["speedup"],
                    "ratio": other and stats["speedup"] / other["speedup"],
                    "acceptance_length_70b": stats["acceptance_length"],
                    "acceptance_length_8b": other and other["acceptance_length"],
                    "plain_tokens_s_70b": stats["plain_tokens_s"],
                    "plain_tokens_s_8b": other and other["plain_tokens_s"],
                    "best_k_70b": g.get("best_k"),
                    "best_k_8b": ref and ref.get("best_k"),
                }
            )
    return {"reference_blocks": reference["blocks"], "rows": rows}


def fmt(value, spec=".2f", suffix=""):
    return "–" if value is None else f"{value:{spec}}{suffix}"


def comparison_section(comparison: dict, ks: list[int], cs: list[int]) -> list[str]:
    by = {(r["group"], r["concurrency"], r["k"]): r for r in comparison["rows"]}
    lines = [
        "## 70B vs 8B at the same k and C",
        "",
        "8B: `results/8b/k-headline/report-20261122` (controlled Clariden, TP1, same suite, "
        "corpus and engine limits). Cell: 70B speedup (8B speedup) [70B ÷ 8B].",
        "",
        "| Group | k | " + " | ".join(f"C={c}" for c in cs) + " |",
        "|---" * (len(cs) + 2) + "|",
    ]
    for group in GROUPS:
        for k in ks:
            cells = []
            for c in cs:
                r = by.get((group, c, k))
                cells.append(
                    "–"
                    if r is None
                    else f"{fmt(r['speedup_70b'], '.2f', 'x')} "
                    f"({fmt(r['speedup_8b'], '.2f', 'x')}) [{fmt(r['ratio'])}]"
                )
            lines.append(f"| {group} | {k} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "### Best k per load",
        "",
        "| Group | " + " | ".join(f"C={c} 70B / 8B" for c in cs) + " |",
        "|---" * (len(cs) + 1) + "|",
    ]
    for group in GROUPS:
        cells = []
        for c in cs:
            r = by.get((group, c, ks[0]))
            cells.append("–" if r is None else f"k={r['best_k_70b']} / k={r['best_k_8b']}")
        lines.append(f"| {group} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "### Acceptance length",
        "",
        "| Group | " + " | ".join(f"k={k} 70B / 8B" for k in ks) + " |",
        "|---" * (len(ks) + 1) + "|",
    ]
    for group in GROUPS:
        cells = []
        for k in ks:
            r = by.get((group, cs[0], k))
            cells.append(
                "–"
                if r is None
                else f"{fmt(r['acceptance_length_70b'])} / {fmt(r['acceptance_length_8b'])}"
            )
        lines.append(f"| {group} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "### Plain output tok/s (geomean over slices)",
        "",
        "| Group | " + " | ".join(f"C={c} 70B / 8B" for c in cs) + " |",
        "|---" * (len(cs) + 1) + "|",
    ]
    for group in GROUPS:
        cells = []
        for c in cs:
            r = by.get((group, c, ks[0]))
            cells.append(
                "–"
                if r is None
                else f"{fmt(r['plain_tokens_s_70b'], '.0f')} / {fmt(r['plain_tokens_s_8b'], '.0f')}"
            )
        lines.append(f"| {group} | " + " | ".join(cells) + " |")
    return lines + [""]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--campaign-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--generator", type=Path, default=GENERATOR)
    parser.add_argument("--reference-8b", type=Path, default=REFERENCE_8B)
    parser.add_argument("--include-incomplete", action="store_true")
    args = parser.parse_args()
    root = args.campaign_dir
    suite = task_speed.load_suite(root / "suite.yaml")
    campaign = kgrid.load_campaign(root / "campaign.yaml")
    generator = load_generator(args.generator)
    found, excluded, status = select_blocks(root, suite, args.include_incomplete)
    if not found:
        sys.exit("no complete block yet (--include-incomplete for a preview)")
    result = generator.analyse(suite, found)
    records = (
        json.loads((root / "windows.json").read_text()) if (root / "windows.json").exists() else []
    )
    reference = json.loads(args.reference_8b.read_text())
    comparison = compare_8b(result, reference)
    report = retitle(
        generator.render(suite, result),
        "70B DSpark e10 at k = " + ", ".join(map(str, result["ks"])) + ": platform speedups",
        description(campaign, records),
    )
    report = (
        report.rstrip("\n")
        + "\n\n"
        + "\n".join(
            windows_section(root, status, suite, excluded)
            + comparison_section(comparison, result["ks"], suite["concurrencies"])
        )
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "k-grid-results.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.output / "comparison-8b.json").write_text(json.dumps(comparison, indent=2) + "\n")
    generator.write_headline(args.output / "headline.csv", suite, result)
    (args.output / "REPORT.md").write_text(report)
    print(
        json.dumps(
            {
                "blocks": list(found),
                "excluded_blocks": excluded,
                **{
                    f"k{k}": {
                        "rows": len(d["rows"]),
                        "missing": len(d["missing"]),
                        "rejected": len(d["rejected"]),
                    }
                    for k, d in result["per_k"].items()
                },
            }
        )
    )


if __name__ == "__main__":
    main()
