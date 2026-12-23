"""Create the local chart and tables from a validated report. No network access."""

import argparse
import json
from pathlib import Path
from statistics import geometric_mean, mean

from inference import NAMES, TAIL

LABELS = ("Plain", "Plain restart", "General k3", "General k7", "Specialist k3", "Specialist k7")


def rate(blocks, name):
    return geometric_mean(b[name]["correct_calls_s"] for b in blocks)


def interval(row):
    return f"{row['ratio'] - 1:+.1%} [{row['lower'] - 1:+.1%}, {row['upper'] - 1:+.1%}]"


def contrasts(report):
    on, off = report["selected"]
    return [
        ("Selected", f"{off}/{on}"),
        ("Both k3", f"{NAMES[4]}/{NAMES[2]}"),
        ("Both k7", f"{NAMES[5]}/{NAMES[3]}"),
    ]


def tables(report):
    lines = [
        "# Apertus 1.5 8B tool use with thinking disabled",
        "",
        "General and specialist denote the thinking-on and thinking-off training modes. "
        "Every request disables thinking. Rates and p95 ratios are geometric means of eight "
        "paired allocations. Other latency and length columns average the per-block quantiles. "
        "Times are in milliseconds. Counts include all blocks.",
    ]

    def header(title, fields):
        lines.extend(
            ["", f"### {title}", "", fields, " | ".join(["---"] * (fields.count("|") + 1))]
        )

    def row(*fields):
        lines.append(" | ".join(map(str, fields)))

    for load, data in report["loads"].items():
        lines.extend(["", f"## Concurrency {load}"])
        arms = data["official"]["arms"]
        header(
            "Greedy timing",
            "Deployment | Correct calls/s | vs plain [95% CI] | Requests/s | "
            "Output tokens/s | Correct p50 / p95 | TTFT p50 / p95 | TPOT p50 / p95 | "
            "End-to-end p50 / p95 | Output length p50 / p95",
        )
        for name, label in zip(NAMES, LABELS, strict=True):
            blocks = data["blocks"]
            rows = [b[name] for b in blocks]
            pair = data["comparisons"].get(f"{name}/{NAMES[0]}")
            row(
                label,
                f"{rate(blocks, name):.2f}",
                interval(pair) if pair else "Control",
                *(f"{geometric_mean(r[m] for r in rows):.2f}" for m in ("requests_s", "tokens_s")),
                *(
                    " / ".join(f"{mean(r[m][q] for r in rows):.1f}" for q in ("p50", "p95"))
                    for m in ("correct_ms", *TAIL, "completion_tokens")
                ),
            )

        header(
            "Specialist relative to general",
            "Lengths | Correct calls/s [95% CI] | p95 TTFT | p95 TPOT | p95 end-to-end",
        )
        for label, key in contrasts(report):
            comp = data["comparisons"][key]
            row(label, interval(comp), *(f"{comp['p95_ratios'][m] - 1:+.1%}" for m in TAIL))

        header("BFCL v3", "Category | Tasks | " + " | ".join(LABELS))
        row("Overall", 4441, *(f"{arms[a]['overall']:.2%}" for a in NAMES))
        for cat, values in arms[NAMES[0]]["categories"].items():
            row(
                cat.replace("_", " "),
                values["total"],
                *(f"{arms[a]['categories'][cat]['accuracy']:.2%}" for a in NAMES),
            )
        lines.extend(
            [
                "",
                "Overall averages the non-live, live and multi-turn group scores. "
                "The three relevance and irrelevance rows are reported separately.",
            ]
        )
        header(
            "Official diagnostics",
            "Deployment | HTTP attempts | Transport | HTTP errors | "
            "Timeouts | Other no response | Truncated | Malformed | Unparsed markers | "
            "Parser exceptions | Function set | "
            "Arguments given matching functions | Complete set | Multi-turn serving p50 / p95 | "
            "Tool execution p50 / p95",
        )
        for name, label in zip(NAMES, LABELS, strict=True):
            d = arms[name]["diagnostics"]
            arg = d["argument_accuracy"]
            row(
                label,
                d["requests"],
                f"{d['transport']:.3%}",
                sum(d["http_errors"].values()),
                d["timeouts"],
                d["other_no_response"],
                d["truncated"],
                d["malformed"],
                d["unparsed_marker"],
                d["resources"]["parser_exceptions"],
                f"{d['function_accuracy']:.2%}",
                "—" if arg is None else f"{arg:.2%}",
                f"{d['full_call_set_accuracy']:.2%}",
                *(
                    " / ".join(
                        f"{d['multi_turn'][m][q]:.1f}" if d["multi_turn"][m][q] is not None else "—"
                        for q in ("p50", "p95")
                    )
                    for m in ("serve", "tool")
                ),
            )
        header(
            "Greedy reliability",
            "Deployment | Transport | HTTP errors | Timeouts | Other no response | "
            "Truncated | Malformed | Unparsed markers | "
            "Parser exceptions | Reliable blocks | Greedy passes",
        )
        for name, label in zip(NAMES, LABELS, strict=True):
            rows = [b[name] for b in data["blocks"]]
            row(
                label,
                f"{mean(r['transport'] for r in rows):.3%}",
                sum(sum(r["http_errors"].values()) for r in rows),
                *(
                    sum(r[m] for r in rows)
                    for m in (
                        "timeouts",
                        "other_no_response",
                        "truncated",
                        "malformed",
                        "unparsed_marker",
                    )
                ),
                sum(r["resources"]["parser_exceptions"] for r in rows),
                sum(r["reliable"] for r in rows),
                "Control" if name in NAMES[:2] else sum(r["greedy"] for r in rows),
            )
        header(
            "Greedy decoding and memory",
            "Deployment | Drafts | Draft tokens | Accepted tokens | "
            "Acceptance by position | GPU used (MiB) | KV peak | Preemptions",
        )
        for name, label in zip(NAMES, LABELS, strict=True):
            records = [b[name]["resources"] for b in data["blocks"]]
            drafts = sum(r["drafts"] for r in records)
            positions = [
                sum(r["drafts"] * r["acceptance_per_position"][i] for r in records) / drafts
                for i in sorted(records[0]["acceptance_per_position"], key=int)
            ]
            kv = max(
                (r["peak_kv_fraction"] for r in records if r["peak_kv_fraction"] is not None),
                default=None,
            )
            pre = [v for r in records for v in r["preemptions"]]
            row(
                label,
                drafts,
                sum(r["draft_tokens"] for r in records),
                sum(r["accepted_tokens"] for r in records),
                " / ".join(f"{v:.1%}" for v in positions) or "—",
                round(mean(r["gpu_used_mib"]["mean"] for r in records)),
                f"{kv:.2%}" if kv is not None else "—",
                int(sum(pre)) if None not in pre else "—",
            )
        lines.extend(
            [
                "",
                "GPU memory is the mean usage after each timed cell. "
                "KV peak is the largest sampled cache fraction. A dash denotes an "
                "unavailable or inapplicable measurement.",
            ]
        )
        header(
            "Selected accuracy bounds",
            "Candidate | Reference | BFCL difference | One-sided 95% lower bound | Above −2 pp",
        )
        for name in report["selected"]:
            for ref in (*NAMES[:2], *report["selected"]):
                if name == ref:
                    continue
                gap = data["official"]["accuracy"]["comparisons"][name][ref]
                row(
                    name,
                    ref,
                    f"{100 * gap['delta']:+.2f} pp",
                    f"{100 * gap['lower']:+.2f} pp",
                    "Yes" if gap["passes"] else "No",
                )
    return "\n".join(lines) + "\n"


def chart(report, dest):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    ink, blue, orange = "#15283d", "#14658b", "#a8440a"
    with plt.rc_context(
        {
            "text.color": ink,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "xtick.color": ink,
            "ytick.color": ink,
            "font.size": 11,
        }
    ):
        fig, (left, right) = plt.subplots(1, 2, figsize=(13, 6.6))
        fig.subplots_adjust(top=0.73, bottom=0.22, left=0.165, right=0.97, wspace=0.52)
        fig.text(
            0.04,
            0.91,
            "Apertus 1.5 8B   /   Tool use with thinking disabled",
            size=21,
            weight="bold",
        )
        on, off = report["selected"]
        fig.text(
            0.04,
            0.835,
            f"Selected specialist k{off[-1]} vs general k{on[-1]} at C32"
            f"     {interval(report['primary'])}     ·     95% paired CI",
            size=14,
        )
        left.set_title("Correct calls per second at C32", loc="left", pad=15, weight="bold")
        blocks = report["loads"]["32"]["blocks"]
        rates = [rate(blocks, n) for n in NAMES]
        left.barh(range(6), rates, color=["#798897"] * 2 + [blue] * 2 + [orange] * 2, height=0.6)
        left.set_yticks(range(6), LABELS)
        left.invert_yaxis()
        left.set_xlim(0, max(rates) * 1.27)
        for i, value in enumerate(rates):
            left.text(value + max(rates) * 0.025, i, f"{value:.2f}", va="center")
        right.set_title("Specialist gain over general", loc="left", pad=15, weight="bold")
        right.axvline(0, color=ink, lw=1)
        right.axvline(0.1, color="#786558", ls="--", lw=1.5)
        labels = []
        for load, color in [("32", orange), ("1", blue)]:
            for label, key in contrasts(report):
                row = report["loads"][load]["comparisons"][key]
                y = 5 - len(labels)
                labels.append(f"C{load}   {label}")
                right.plot([row["lower"] - 1, row["upper"] - 1], [y, y], color=color, lw=2)
                right.scatter(row["ratio"] - 1, y, s=65, color=color, zorder=5)
        right.set_yticks(range(5, -1, -1), labels)
        right.set_ylim(-0.6, 5.6)
        right.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        right.locator_params(axis="x", nbins=5)
        for ax in (left, right):
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#e3e9ed")
            ax.tick_params(length=0, pad=8)
        fig.text(
            0.04,
            0.095,
            "Each block covers 2,501 tasks. Only fully correct call sets earn credit."
            "   ·   Eight paired blocks per load.",
        )
        fig.text(
            0.04,
            0.046,
            "Bars show geometric means per GH200. Lines show 95% intervals."
            "   ·   The dashed line marks the 10% release threshold.",
        )
        fig.savefig(dest, dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    result = json.loads(args.report.read_text())
    args.report.with_name("tables.md").write_text(tables(result))
    chart(result, args.report.with_name("comparison.png"))
