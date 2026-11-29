"""Reduce the pinned-rank Chonk admission probes and plot simultaneous running/queued counts."""

import argparse
import json
import re
from pathlib import Path
from statistics import median

DEPTHS = (0, 3, 4, 5, 7)
WINDOW = 10
RANKS = range(4)
PREFIX = "vllm:"
METRICS = (
    "num_requests_running",
    "num_requests_waiting",
    "kv_cache_usage_perc",
    "num_preemptions_total",
)


def configuration(path):
    keys = (
        "block_size",
        "num_gpu_blocks",
        "kv_cache_size_tokens",
        "kv_cache_memory_bytes",
        "enable_prefix_caching",
        "cache_dtype",
        "mamba_block_size",
    )
    configs = {}
    for line in path.read_text().splitlines():
        if not line.startswith("vllm:cache_config_info{"):
            continue
        labels = dict(re.findall(r'(\w+)="([^"]*)"', line))
        configs[int(labels["engine"])] = {k: labels[k] for k in keys}
    if set(configs) != set(RANKS) or any(c != configs[0] for c in configs.values()):
        raise ValueError("Cache configuration is missing or differs across engines")
    if configs[0]["kv_cache_memory_bytes"] != str(16 * 2**30):
        raise ValueError("Unexpected cache budget")
    return configs[0]


def observation(record, start):
    # Use the end of each scrape so a slow response cannot enter the 10 s interval early.
    if not record.get("gauges") or not 0 <= record["end"] - start <= WINDOW:
        return {}
    out = {r: {} for r in RANKS}
    for name, labels, value in record["gauges"]:
        name = name.removeprefix(PREFIX)
        if name in METRICS:
            out[int(labels["engine"])][name] = value
    if any(set(v) != set(METRICS) for v in out.values()):
        return {}
    return out


def rank_summary(readings):
    if not readings:
        return {"full_offer_scrapes": 0}
    times, records = zip(*readings, strict=True)
    runs = [r["num_requests_running"] for r in records]
    return dict(
        full_offer_scrapes=len(records),
        first_s=times[0],
        last_s=times[-1],
        running_median=median(runs),
        running_range=[min(runs), max(runs)],
        waiting_median=median(r["num_requests_waiting"] for r in records),
        cache_used_fraction_median=median(r["kv_cache_usage_perc"] for r in records),
        preemptions_total_last=records[-1]["num_preemptions_total"],
    )


def measure(run, k):
    arm = run / ("admission-plain" if k == 0 else f"admission-k{k}")
    win = arm / "window"
    if not (arm / "complete-time.txt").is_file():
        raise ValueError(f"Incomplete arm {arm.name}")
    meta = json.loads((win / "summary.json").read_text())
    if (
        meta["offered_per_rank"] != {str(i): 64 for i in RANKS}
        or meta["errors"]
        or meta["forbidden_tokens_seen"]
        or meta["http_200"] != 256
    ):
        raise ValueError("Invalid fixed-offer measurement")
    start = meta["start"]
    full_by_rank = {r: [] for r in RANKS}
    stats = {r: [] for r in RANKS}
    joint = []
    for line in (win / "gauges.jsonl").read_text().splitlines():
        record = json.loads(line)
        obs = observation(record, start)
        if not obs:
            continue
        t = record["end"] - start
        summed = []
        for r, vals in obs.items():
            n = vals["num_requests_running"] + vals["num_requests_waiting"]
            if n > 64:
                raise ValueError("Rank exceeded offered count")
            stats[r].append((t, n))
            summed.append(n)
            if n == 64:
                full_by_rank[r].append((t, vals))
        if sum(summed) == 256:
            joint.append((t, sum(v["num_requests_running"] for v in obs.values())))
    return dict(
        k=k,
        cache=configuration(win / "before.prom"),
        ranks={r: rank_summary(x) for r, x in full_by_rank.items()},
        max_offered_seen={r: max((n for _, n in x), default=None) for r, x in stats.items()},
        simultaneous_full_offer_scrapes=len(joint),
        simultaneous_running_per_node_median=median(n for _, n in joint) if joint else None,
        arm=arm.name,
        first_window_s=WINDOW,
        requests_completed_within_probe=meta["finished_before_close"],
        prompt_sha256=meta["manifest_sha256"],
        tokenizer_sha256=meta["tokenizer_sha256"],
    )


def plot(data, dest):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    if dest.exists():
        raise FileExistsError(dest)
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    colors = ["#17645B", "#3374A9", "#AF542C", "#765291"]
    for i, arm in enumerate(data["arms"]):
        for rank, color in enumerate(colors):
            row = arm["ranks"][str(rank)]
            if row["full_offer_scrapes"]:
                m = row["running_median"]
                lo, hi = row["running_range"]
                ax.errorbar(
                    i + (rank - 1.5) * 0.075,
                    m,
                    [[m - lo], [hi - m]],
                    fmt="o",
                    capsize=2.5,
                    color=color,
                    label=f"Engine {rank}" if i == 0 else None,
                )
        medians = [v.get("running_median") for v in arm["ranks"].values()]
        if medians[0] is not None and len(set(medians)) == 1:
            ax.annotate(
                f"{medians[0]:g}",
                (i, medians[0]),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    ax.axhline(64, color="#555555", ls="--", lw=1, label="64 offered")
    ax.set(
        xticks=range(len(DEPTHS)),
        xticklabels=["Plain", "3", "4", "5", "7"],
        xlabel="Draft length",
        ylabel="Requests running per GPU",
        ylim=(0, 69),
        title="Initial Chonk admission with 16 GiB of cache per GPU",
    )
    ax.yaxis.set_major_locator(MaxNLocator(6, integer=True))
    ax.grid(axis="y", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncols=3, frameon=False, loc="lower left")
    fig.savefig(dest, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("reduce", "plot"))
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    if args.operation == "plot":
        plot(json.loads(args.source.read_text()), args.dest)
    else:
        arms = [measure(args.source, k) for k in DEPTHS]
        if len({(a["prompt_sha256"], a["tokenizer_sha256"]) for a in arms}) != 1:
            raise ValueError("Inputs differ")
        report = dict(deployment=(args.source / "launch.txt").read_text().splitlines(), arms=arms)
        with args.dest.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
