"""Compare the 70B and 8B DSpark drafters at C=1 on the same prompts.

The 70B per-task run measured the first 8 of the 32 prompts per slice that the 8B
k=3/5/7 run (results/8b/k-headline, job 4004240) measured. This recomputes both
models' C=1 speedups on exactly those 8 prompts, from per-request logs, with one
definition: output tok/s = summed completion tokens / summed end-to-end time, and
speedup = drafter tok/s / plain tok/s on the same prompts. The 8B value is the
geometric mean over its 4 blocks; the 70B has one deployment per arm. Only k=3 and
k=7 are compared, the draft lengths both runs measured.

  python3 experiments/system-70b/dspark-10ep-task-speed/compare-8b-same-prompts.py \
    --sweeps results/70b/sweeps \
    --k8 <extracted 8B controlled-20261122T172956Z dir with block-*/<arm>/<slice>/<slice>/c1/requests.jsonl> \
    --output results/70b/task-speed/report-20261201/70b-vs-8b-same-prompts.md

The 8B requests.jsonl files come from the raw archive recorded in
results/8b/k-headline/controlled-20261122T172956Z-raw.tar.gz.sha256.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
SUITE = REPO_ROOT / "experiments" / "task-speed" / "suite.yaml"
ARMS_70B = {
    "plain": "dspark-10ep-task-speed-plain-20261201T091314Z/plain-tp4",
    "k3": "dspark-10ep-task-speed-k3-20261201T091427Z/dspark-e10-k3-tp4",
    "k7": "dspark-10ep-task-speed-k7-20261201T091431Z/dspark-e10-k7-tp4",
}
CLASSES = ("id", "near-id", "ood-task", "ood-language")


def load(path: Path) -> dict[str, dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {row["prompt_id"]: row for row in rows if row.get("success", True)}


def tok_s(rows: list[dict]) -> float:
    return sum(r["completion_tokens"] for r in rows) / sum(r["e2e_ms"] for r in rows) * 1000


def per_step(rows: list[dict]) -> float:
    return sum(r["completion_tokens"] for r in rows) / sum(len(r["stream_event_gaps_ms"]) + 1 for r in rows)


def geomean(values: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in values) / len(values))


def arm_dir_8b(block: Path, arm: str) -> Path:
    names = {"plain": ("plain",), "k3": ("dspark-k3",), "k7": ("dspark-k7",)}[arm]
    for name in names:
        if (block / name).is_dir():
            return block / name
    raise SystemExit(f"{block}: no directory for arm {arm} ({sorted(p.name for p in block.iterdir())})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweeps", type=Path, required=True)
    parser.add_argument("--k8", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    suite = yaml.safe_load(SUITE.read_text())
    slices = [(s["label"], s["class"]) for s in suite["slices"]]
    blocks = sorted(p for p in args.k8.iterdir() if p.is_dir() and p.name.startswith("block-"))
    if len(blocks) != 4:
        raise SystemExit(f"expected 4 blocks, found {[b.name for b in blocks]}")

    table, by_class = [], {c: {"70": {"k3": [], "k7": []}, "8": {"k3": [], "k7": []}} for c in CLASSES + ("all",)}
    for label, cls in slices:
        c1 = Path(label) / label / "c1" / "requests.jsonl"
        big = {arm: load(args.sweeps / rel / c1) for arm, rel in ARMS_70B.items()}
        ids = sorted(big["k7"])
        if len(ids) != 8 or any(sorted(big[a]) != ids for a in big):
            raise SystemExit(f"{label}: 70B arms do not share the same 8 successful prompts")
        row = {"slice": label, "class": cls}
        for k in ("k3", "k7"):
            row[f"70_{k}"] = tok_s([big[k][i] for i in ids]) / tok_s([big["plain"][i] for i in ids])
            row[f"70_acc_{k}"] = per_step([big[k][i] for i in ids])
            ratios, accs, all32 = [], [], []
            for block in blocks:
                plain = load(arm_dir_8b(block, "plain") / c1)
                draft = load(arm_dir_8b(block, k) / c1)
                missing = [i for i in ids if i not in plain or i not in draft]
                if missing:
                    raise SystemExit(f"{label} {block.name} {k}: 8B lacks prompts {missing}")
                ratios.append(tok_s([draft[i] for i in ids]) / tok_s([plain[i] for i in ids]))
                accs.append(per_step([draft[i] for i in ids]))
                shared = sorted(set(plain) & set(draft))
                all32.append(tok_s([draft[i] for i in shared]) / tok_s([plain[i] for i in shared]))
            row[f"8_{k}"] = geomean(ratios)
            row[f"8_acc_{k}"] = sum(accs) / len(accs)
            row[f"8_all32_{k}"] = geomean(all32)
            for c in (cls, "all"):
                by_class[c]["70"][k].append(row[f"70_{k}"])
                by_class[c]["8"][k].append(row[f"8_{k}"])
        table.append(row)

    def best(r: dict, model: str) -> str:
        k = max(("k3", "k7"), key=lambda kk: r[f"{model}_{kk}"])
        return f"{r[f'{model}_{k}']:.2f}x ({k})"

    lines = [
        "# 70B vs 8B DSpark at C=1 on the same prompts",
        "",
        "Both models on the same 8 prompts per slice (the 70B run's), C=1, k=3 and k=7 only. "
        "Output tok/s = summed completion tokens / summed end-to-end time; speedup = drafter / plain "
        "on the same prompts. 8B: geometric mean over its 4 blocks (job 4004240, one GH200, TP1). "
        "70B: one deployment per arm (jobs 4078986/88/89, one GH200 node, TP4). Tokens per step = "
        "completion tokens / stream events. Same container image and identical DSpark vLLM overlays. "
        "Generated by `experiments/system-70b/dspark-10ep-task-speed/compare-8b-same-prompts.py`.",
        "",
        "## By class (geometric mean over slices)",
        "",
        "| Class | 70B k=3 | 8B k=3 | 70B k=7 | 8B k=7 |",
        "|---|---|---|---|---|",
    ]
    for c in ("all",) + CLASSES:
        d = by_class[c]
        lines.append(
            f"| {c} ({len(d['70']['k3'])}) | {geomean(d['70']['k3']):.2f}x | {geomean(d['8']['k3']):.2f}x "
            f"| {geomean(d['70']['k7']):.2f}x | {geomean(d['8']['k7']):.2f}x |"
        )
    lines += [
        "",
        "## By slice",
        "",
        "| Slice | Class | 70B best | 8B best (same 8) | 8B k=7, all 32 prompts | Tokens/step k=7 70B | 8B |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in table:
        lines.append(
            f"| {r['slice']} | {r['class']} | {best(r, '70')} | {best(r, '8')} | {r['8_all32_k7']:.2f}x "
            f"| {r['70_acc_k7']:.2f} | {r['8_acc_k7']:.2f} |"
        )
    lines.append("")
    args.output.write_text("\n".join(lines))
    (args.output.with_suffix(".json")).write_text(json.dumps({"rows": table}, indent=1) + "\n")


if __name__ == "__main__":
    main()
