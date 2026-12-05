"""Build the predeclared grouped comparisons from the per-slice confirmation reports."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
from pathlib import Path

from .dspark_paired import BLOCKS, HEADS, LOADS, MODES, SAMPLED, SEEDS, SLICES
from .stats import percentile

BLOCK_IDS = range(1, BLOCKS["confirm"] + 1)


def gate_index(paths: list[Path]) -> dict:
    gates = {}
    for path in paths:
        document = json.loads(path.read_text())
        records = document["gates"] if isinstance(document, dict) else document
        for record in records:
            key = (
                record["deployment_id"],
                record["arm"],
                record["mode"],
                record["block"],
                record["partition"],
                record["k"],
            )
            if key in gates or type(record["passed"]) is not bool:
                raise ValueError(f"duplicate or unscored correctness gate in {path}: {key}")
            gates[key] = record["passed"]
    return gates


def median_interval(values: list[float]) -> list[float]:
    medians = [
        statistics.median(sample) for sample in itertools.product(values, repeat=len(values))
    ]
    return [percentile(medians, 0.025), percentile(medians, 0.975)]


def observed_quality(rows: list[dict]) -> dict:
    """Aggregate within each deployment first. Retain each seed's five-block median."""
    result = {}
    for row in rows:
        key = (row["slice"], row["seed"])
        if key in result:
            raise ValueError(f"duplicate sampled comparison {key}")
        pairs = row["pairs"]
        if sorted(p["block"] for p in pairs) != list(BLOCK_IDS):
            continue
        metrics = ["completion_rate"]
        if row["slice"] == "math-gsm8k":
            metrics.append("gsm8k_accuracy")
        result[key] = {
            metric: statistics.median(
                pair["numerator"]["quality"][metric] - pair["denominator"]["quality"][metric]
                for pair in pairs
            )
            for metric in metrics
        }
    return result


def comparison(
    report: dict,
    gates: dict,
    head: str,
    comparator: str,
    mode: str,
    load: int,
    slices: tuple,
    threshold: float,
) -> dict:
    rows = [
        row
        for row in report["rows"]
        if (row["numerator_arm"], row["denominator_arm"], row["mode"], row["concurrency"])
        == (head, comparator, mode, load)
    ]
    result = {
        "numerator": head,
        "denominator": comparator,
        "mode": mode,
        "concurrency": load,
        "slices": slices,
        "throughput_threshold": threshold,
        "effects": [],
        "verdict": "inconclusive",
        "reasons": [],
    }
    by_slice = {
        row["slice"]: row for row in rows if row["sampler"] == "greedy" and row["slice"] in slices
    }
    if len(by_slice) != len(slices) or any(
        sorted(p["block"] for p in row["pairs"]) != list(BLOCK_IDS) for row in by_slice.values()
    ):
        result["reasons"].append("requires five valid, paired blocks for each requested slice")
        return result

    blocks = {block: [] for block in BLOCK_IDS}
    tail = {}
    for label, row in by_slice.items():
        for pair in row["pairs"]:
            block = pair["block"]
            speedup = pair["speedup"]
            if not math.isfinite(speedup) or speedup <= 0:
                raise ValueError(f"invalid speedup in {label}, block {block}")
            blocks[block].append(speedup)
        tail[label] = {}
        for metric in ("p95_ttft_ratio", "p95_tpot_ratio"):
            ratios = [p[metric] for p in row["pairs"]]
            if any(r is None or not math.isfinite(r) or r <= 0 for r in ratios):
                tail[label][metric] = None
                result["reasons"].append(f"{label} lacks a measured {metric} in every block")
            else:
                tail[label][metric] = statistics.median(ratios)

    required_rows = list(by_slice.values())
    if report["size"] == "70b" and mode == "on":
        required_rows.extend(row for row in rows if row["sampler"] == "sample")
    missing, failed = set(), set()
    for row in required_rows:
        for pair in row["pairs"]:
            for side, arm in (("numerator", head), ("denominator", comparator)):
                if arm != "plain":
                    dep = pair[side]
                    key = (
                        dep["deployment_id"],
                        arm,
                        mode,
                        pair["block"],
                        pair["partition"],
                        dep["k"],
                    )
                    if key not in gates:
                        missing.add(str(key))
                    elif not gates[key]:
                        failed.add(str(key))

    effects = [statistics.geometric_mean(values) for values in blocks.values()]
    estimate = statistics.median(effects)
    low, high = median_interval(effects)
    result.update(
        effects=effects,
        median=estimate,
        interval_95=[low, high],
        median_p95_ratios_by_slice=tail,
        missing_correctness=sorted(missing),
        failed_correctness=sorted(failed),
    )
    if missing:
        result["reasons"].append("missing deployment correctness controls")
    if failed:
        result["reasons"].append("failed calibrated greedy correctness")
    if any(
        ratio is not None and ratio > 1.10 for values in tail.values() for ratio in values.values()
    ):
        result["reasons"].append("p95 latency exceeds 1.10× comparator on at least one slice")
    if report["size"] == "70b" and mode == "on":
        quality = observed_quality([row for row in rows if row["sampler"] == "sample"])
        result["sampled_quality"] = [
            {"slice": key[0], "seed": key[1], **value} for key, value in sorted(quality.items())
        ]
        if set(quality) != set(itertools.product(SAMPLED, SEEDS)):
            result["reasons"].append("missing matched sampling blocks or seeds")
        elif any(
            delta <= -0.05 + 1e-12 for values in quality.values() for delta in values.values()
        ):
            result["reasons"].append(
                "sampled accuracy or completion fell by five percentage points"
            )
    if estimate < threshold or low <= 1.0:
        result["reasons"].append("throughput threshold or interval criterion unmet")
    if report["complete"] is not True:
        result["reasons"].append("confirmation matrix is incomplete")
        return result
    if not result["reasons"]:
        result["verdict"] = "meets operating-point criteria"
    elif failed:
        result["verdict"] = "blocked by greedy correctness"
    elif any("five percentage points" in reason for reason in result["reasons"]):
        result["verdict"] = "quality review required"
    elif high < threshold and not missing:
        result["verdict"] = "throughput below threshold"
    return result


def summarize(report: dict, gates: dict) -> dict:
    size = report["size"]
    slices = SLICES if size == "8b" else SAMPLED
    head = "think-on" if size == "8b" else "think-off"
    results = [
        comparison(
            report,
            gates,
            arm,
            "plain",
            mode,
            load,
            slices,
            1.10 if size == "70b" and mode == "on" else 1.0,
        )
        for mode in MODES
        for arm in HEADS[size]
        for load in LOADS
    ]
    specialist = None
    if size == "8b":
        general_modes = {
            row["mode"]
            for row in results
            if row["numerator"] == head and row["verdict"] == "meets operating-point criteria"
        }
        for load in LOADS:
            direct = comparison(report, gates, "think-off", head, "off", load, SLICES, 1.10)
            results.append(direct)
            if load == 32:
                specialist = direct["verdict"]
                plain = next(
                    r
                    for r in results
                    if (r["numerator"], r["denominator"], r["mode"], r["concurrency"])
                    == ("think-off", "plain", "off", load)
                )
                if specialist == "meets operating-point criteria":
                    if plain["verdict"] != specialist:
                        specialist = "specialist gain over plain unconfirmed"
                    elif general_modes == set(MODES):
                        specialist = "publish specialist for thinking-off at C=32"
                    else:
                        specialist = "specialist gain confirmed, general head qualification open"
    return {
        "size": size,
        "matrix_complete": report["complete"],
        "comparisons": results,
        "specialist_at_c32": specialist,
    }


def chart(reports: list[dict], path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    colors = {"think-on": "#176b70", "think-off": "#a14c23"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), layout="constrained", sharex=True)
    for ax, report in zip(axes, reports, strict=True):
        size = report["size"]
        rows = [
            r
            for r in report["comparisons"]
            if r["denominator"] == "plain" or r["concurrency"] == 32
        ]
        ax.axvline(1.0, color="#3e464e", lw=1)
        ax.axvline(1.10, color="#727981", lw=0.9, ls=":")
        labels = []
        for index, row in enumerate(rows):
            mode, arm = row["mode"], row["numerator"].removeprefix("think-")
            direct = row["denominator"] != "plain"
            label = f"Mode {mode} · head {arm} · C={row['concurrency']}"
            if direct:
                label = "Mode off · off head / on head · C=32"
                ax.axhline(index - 0.5, color="#c7ccd0", lw=0.7)
            labels.append(label)
            if row["effects"]:
                low, high = row["interval_95"]
                color = "#694d88" if direct else colors[row["numerator"]]
                ax.plot([low, high], [index, index], color=color, lw=1.8)
                ax.scatter(
                    row["effects"],
                    [index + (block - 2) * 0.046 for block in range(5)],
                    s=14,
                    color=color,
                    alpha=0.55,
                )
                ax.scatter(row["median"], index, marker="D", color=color, s=36)
            else:
                ax.annotate(
                    "Incomplete",
                    (1, index),
                    xytext=(6, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=8,
                )
        ax.set_yticks(range(len(labels)), labels=labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xscale("log", base=2)
        ax.set_title("8B TP1 · six slices" if size == "8b" else "70B TP4 · math and code")
        ax.set_xlabel("Paired output throughput ratio")
        ax.grid(axis="x", color="#e1e5e8", linewidth=0.65)
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.suptitle("DSpark throughput across five deployment blocks", fontsize=15)
    fig.supxlabel(
        "Each head is paired with plain serving in the same request mode. "
        "The last 8B row compares the two heads directly.\n"
        "Points show blocks, diamonds show medians, and bars span the 95% deployment interval. "
        "Vertical guides mark 1× and 1.10×.",
        fontsize=9,
    )
    axes[0].xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}×"))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for size in ("8b", "70b"):
        parser.add_argument(f"--report-{size}", type=Path, required=True)
        parser.add_argument(f"--gates-{size}", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = []
    corpus_hashes = set()
    for size in ("8b", "70b"):
        report = json.loads(getattr(args, f"report_{size}").read_text())
        if report["size"] != size:
            parser.error(f"expected a {size} confirmation report")
        corpus_hashes.add(report["corpus_sha256"])
        results.append(summarize(report, gate_index(getattr(args, f"gates_{size}"))))
    if len(corpus_hashes) != 1:
        parser.error("target reports use different corpus hashes")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "decisions.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    chart(results, args.out / "dspark-paired-speedup.png")


if __name__ == "__main__":
    main()
