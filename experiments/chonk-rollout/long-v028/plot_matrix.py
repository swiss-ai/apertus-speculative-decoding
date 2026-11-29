"""Plot five matched Chonk rollout arms, initial admission, and paired answer scores."""

from pathlib import Path

import matplotlib
from matrix_inputs import ARMS, BASELINE, BLOCKS, QUALITY_FLOOR, cli, read
from quality import RECIPE

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LABEL = {
    "compact-k3": "Compact k=3",
    "snapshot-k5": "Snapshot k=5",
    "compact-k5": "Compact k=5",
    "snapshot-k7": "Snapshot k=7",
    "compact-k7": "Compact k=7",
}
COLOR = {
    "compact-k3": "#21252c",
    "snapshot-k5": "#648d9f",
    "compact-k5": "#006680",
    "snapshot-k7": "#c99476",
    "compact-k7": "#a34b1a",
}
BLOCK_LABELS = ["6 · first", "6 · repeat", "0", "2", "4"]


def plot(data, dest):
    quality = data["quality"]
    fig = plt.figure(figsize=(10.2, 8.0 if quality else 4.2), layout="constrained")
    grid = fig.add_gridspec(2 if quality else 1, 3)
    timing = fig.add_subplot(grid[0, :2])
    admission = fig.add_subplot(grid[0, 2])
    fig.suptitle("Chonk v0.2 · fixed draft length at 16 GiB of cache per GPU", weight="bold")
    for i, arm in enumerate(ARMS):
        x = [j + (i - 2) * 0.13 for j in range(len(BLOCKS))]
        y = [data["full"][block][arm]["group_s"] for block in BLOCKS]
        compact = arm.startswith("compact-")
        timing.scatter(
            x,
            y,
            c=COLOR[arm],
            marker="o" if compact else "s",
            s=50,
            label=LABEL[arm],
            zorder=3,
        )
        observed = data["smoke"][arm]["admission"]["simultaneous_running_per_node"]
        m, lo, hi = (observed[k] / 4 for k in ("median", "min", "max"))
        admission.errorbar(
            m,
            i,
            xerr=[[m - lo], [hi - m]],
            fmt="o" if compact else "s",
            ms=6,
            color=COLOR[arm],
            capsize=3,
        )
    timing.set(
        title="Time to last response",
        xlabel="Development round",
        ylabel="Seconds for 256 requests",
        xticks=range(len(BLOCKS)),
        xticklabels=BLOCK_LABELS,
    )
    timing.legend(fontsize=8, ncol=2, frameon=False)
    admission.axvline(64, color="#a1a6ad", lw=1, ls="--")
    admission.set(
        title="Initial admission",
        xlabel="Requests running per GPU",
        xlim=(0, 68),
        yticks=range(len(ARMS)),
        yticklabels=[LABEL[a] for a in ARMS],
    )
    admission.invert_yaxis()
    timing.grid(axis="y", alpha=0.2)
    admission.grid(axis="x", alpha=0.2)
    axes = [timing, admission]
    if quality:
        ax = fig.add_subplot(grid[1, :])
        pairs = (
            (BASELINE, "compact-k5"),
            (BASELINE, "compact-k7"),
            ("snapshot-k5", "compact-k5"),
            ("snapshot-k7", "compact-k7"),
        )
        labels = []
        for i, (left, right) in enumerate(pairs):
            metric = quality["pooled"][f"{right}_vs_{left}"]["metrics"][RECIPE]
            value = metric["right_minus_left"] * 100
            lo, hi = (item * 100 for item in metric["prompt_bootstrap_95pct"])
            ax.hlines(i, lo, hi, color=COLOR[right], lw=2)
            ax.plot([lo, hi], [i, i], marker="|", color=COLOR[right], ms=8, lw=0)
            ax.scatter(value, i, color=COLOR[right], s=44, zorder=3)
            labels.append(f"{LABEL[right]} − {LABEL[left]}")
        ax.axvline(0, color="#343941", ls=":", lw=1)
        ax.axvline(
            QUALITY_FLOOR * 100,
            color="#999999",
            ls="--",
            lw=1,
            label="Promotion floor versus Compact k=3",
        )
        ax.set(
            title="Development answer reward across 64 distinct prompts",
            xlabel="Percentage-point difference and 95% paired prompt-bootstrap interval",
            yticks=range(len(labels)),
            yticklabels=labels,
            ylim=(len(labels) - 0.5, -0.5),
        )
        ax.grid(axis="x", alpha=0.2)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        axes.append(ax)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    with dest.open("xb") as f:
        fig.savefig(f, format="png", dpi=180)
    plt.close(fig)


def main():
    parser = cli(__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("png", type=Path)
    args = parser.parse_args()
    plot(read(args.results), args.png)


if __name__ == "__main__":
    main()
