"""Export the study's human-readable tables from the archived numerical reports."""

import argparse
import csv
import json
from pathlib import Path

METHODS = {
    "empirical": "Empirical",
    "dcut": "D-cut confidence",
    "calibrated_confidence": "Calibrated confidence",
    "archived_dscale": "Archived DScale",
    "dscale": "MLP",
    "dscale_stats": "MLP + statistics",
    "gru": "GRU",
    "gru_stats": "GRU + statistics",
    "oracle": "Hindsight oracle",
}
POLICIES = {**METHODS, "dscale_algorithm1": "Published DScale rule", "uniform": "Uniform"}
SUBSETS = {"all": "All", "reference_stable": "Stable"}
WORKLOADS = {"math-gsm8k": "GSM8K", "probe-humaneval": "HumanEval", "pooled": "Pooled"}
COMPARISONS = (
    ("gru", "dscale"),
    ("gru_stats", "dscale_stats"),
    ("dscale_stats", "dscale"),
    ("gru_stats", "gru"),
)


def interval(stat, scale=1, digits=2):
    value, low, high = (
        format(stat[key] * scale, f".{digits}f") for key in ("value", "low", "high")
    )
    return f"{value} [{low}, {high}]"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    return "\n".join(lines)


def write_measurements(reports, path):
    predictions, pairs, choices, policies, omissions = [], [], [], [], []
    for model, report in reports.items():
        pooled = report["all"]["pooled"]
        for method, name in METHODS.items():
            stats = pooled["predictions"][method]
            predictions.append(
                (
                    model.upper(),
                    name,
                    interval(stats["exact"], 100, 1),
                    interval(stats["mae"]),
                    interval(stats["brier"], 1, 4),
                )
            )
        for left, right in COMPARISONS:
            stats = pooled["paired"][f"{left} minus {right}"]
            pairs.append(
                (
                    model.upper(),
                    f"{METHODS[left]} − {METHODS[right]}",
                    interval(stats["exact"], 100, 1),
                    interval(stats["mae"]),
                    interval(stats["brier"], 1, 4),
                )
            )
        for subset, label in SUBSETS.items():
            for workload, name in WORKLOADS.items():
                stats = report[subset][workload]
                choice = stats["development_choice"]
                method = choice["method"]
                allocation = stats["allocation"][method]
                choices.append(
                    (
                        model.upper(),
                        label,
                        name,
                        stats["steps"],
                        METHODS[method],
                        interval(stats["predictions"][method]["exact"], 100, 1),
                        interval(allocation["gain_over_dcut_at_eight"], 100),
                        allocation["smallest_budget_matching_dcut_eight"],
                        choice["budget"],
                        interval(choice["gain_over_dcut_eight"], 100),
                    )
                )
                rebuilt = stats["rebuilt_leave_one_out"]
                low, high = rebuilt["ranges"][f"{method}/gain_at_eight"]
                omissions.append(
                    (
                        model.upper(),
                        subset,
                        name,
                        rebuilt["omissions"],
                        f"{low * 100:.2f} to {high * 100:.2f}",
                    )
                )
        for method, name in POLICIES.items():
            stats = pooled["allocation"][method]
            policies.append(
                (
                    model.upper(),
                    name,
                    f"{stats['kept'][7]:,} / {pooled['full_drafts']:,}",
                    f"{stats['committed_per_step']['value'][7]:.3f}",
                    interval(stats["gain_over_dcut_at_eight"], 100),
                    stats["smallest_budget_matching_dcut_eight"],
                )
            )

    sections = [
        "## Prediction on all eligible steps",
        "Each interval is a paired, workload-stratified 95% prompt-bootstrap interval. "
        "Exact accuracy uses rounded expected length. MAE is in draft tokens. "
        "Brier averages the squared reach-probability error across 15 depths.",
        table(("Model", "Method", "Exact accuracy (%)", "MAE", "Brier"), predictions),
        "### Architecture and input statistics",
        "Paired differences compare both architectures at each feature setting and both "
        "feature settings within each architecture. Lower MAE and Brier are better. "
        "Intervals spanning zero are inconclusive.",
        table(
            ("Model", "Comparison", "Exact accuracy (pp)", "MAE difference", "Brier difference"),
            pairs,
        ),
        "## Development-selected predictor and budget",
        "Gain compares committed tokens per request-step, including the anchor, with D-cut at "
        "budget eight. The matching budget is the smallest integer budget meeting D-cut’s "
        "eight-slot progress in that evaluation slice. The final column evaluates the budget "
        "chosen on development.",
        table(
            (
                "Model",
                "Subset",
                "Workload",
                "Steps",
                "Selected predictor",
                "Exact accuracy (%)",
                "Eight-slot gain (%)",
                "Matching budget",
                "Frozen budget",
                "Gain at frozen budget (%)",
            ),
            choices,
        ),
        "### Pooled policies at eight slots",
        table(
            (
                "Model",
                "Policy",
                "Accepted drafts kept / available",
                "Committed per step",
                "Gain over D-cut (%)",
                "Matching budget",
            ),
            policies,
        ),
        "### Sensitivity to cohort membership",
        table(
            (
                "Model",
                "Subset",
                "Workload",
                "Omissions",
                "Selected predictor eight-slot gain range (%)",
            ),
            omissions,
        ),
    ]
    with path.open("x") as file:
        file.write("\n\n".join(sections) + "\n")


def write_calibration(reports, path):
    with path.open("x", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            (
                "model",
                "subset",
                "workload",
                "method",
                "depth",
                "mean_predicted",
                "predicted_low",
                "predicted_high",
                "observed_fraction",
                "observed_low",
                "observed_high",
            )
        )
        for model, report in reports.items():
            for subset, workloads in report.items():
                for workload, stats in workloads.items():
                    observed = stats["observed_reach_by_depth"]
                    for method, metrics in stats["predictions"].items():
                        predicted = metrics["predicted_reach_by_depth"]
                        for depth in range(len(observed["value"])):
                            values = [
                                f"{measure[key][depth]:.7f}"
                                for measure in (predicted, observed)
                                for key in ("value", "low", "high")
                            ]
                            writer.writerow((model, subset, workload, method, depth + 1, *values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reports = {m: json.loads((args.results / f"{m}.json").read_text()) for m in ("4b", "8b")}
    args.output.mkdir(parents=True, exist_ok=True)
    write_measurements(reports, args.output / "measurements.md")
    write_calibration(reports, args.output / "depth-calibration.csv")


if __name__ == "__main__":
    main()
