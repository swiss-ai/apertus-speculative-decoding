"""Reproduce the handover capacity check with an explicit unpadded TP1 byte ledger."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from sizing.config import CHONK
from sizing.memory import kda_state_bytes_per_sequence, kv_bytes_per_token


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--target-tokens", type=int, default=0, help="resident target KV tokens per request"
    )
    parser.add_argument(
        "--draft-tokens", type=int, default=0, help="resident drafter KV tokens per request"
    )
    parser.add_argument(
        "--padding-bytes", type=int, default=0, help="allocator overhead per request"
    )
    parser.add_argument(
        "--budget-bytes", type=int, help="available cache budget in the same accounting domain"
    )
    args = parser.parse_args()
    for value in (args.target_tokens, args.draft_tokens, args.padding_bytes, args.budget_bytes):
        if value is not None and value < 0:
            parser.error("memory inputs must be nonnegative")
    rows = list(csv.DictReader(args.observations.open()))
    heads = CHONK.lin_heads * CHONK.kda_layers
    dim = CHONK.lin_head_dim
    matrix = heads * dim * dim * 4
    conv_input = heads * 3 * dim * 2
    record = heads * dim * (4 + 2 + 2)  # FP32 correction, BF16 key and raw gate
    persistent = kda_state_bytes_per_sequence(CHONK)
    # Five layers, seven KV heads, BF16 in the October base head config.
    draft_per_token = 5 * 7 * 128 * 2 * 2
    common = dict(
        persistent_recurrent=matrix,
        persistent_conv=persistent - matrix,
        target_kv=args.target_tokens * kv_bytes_per_token(CHONK),
        draft_kv=args.draft_tokens * draft_per_token,
        padding=args.padding_bytes,
    )
    output = []
    for row in rows:
        k, offered, observed = (int(row[key]) for key in ("k", "offered", "admitted"))
        # Snapshot slots hold k+1 matrices total, including the persistent state.
        fixed = sum(common.values()) + k * conv_input
        output.append(
            dict(
                k=k,
                offered=offered,
                reported=observed,
                **common,
                spec_conv=k * conv_input,
                spec_snapshots=k * matrix,
                replay_records=(k + 1) * record,
                snapshot_bytes=fixed + k * matrix,
                compact_bytes=fixed + (k + 1) * record,
            )
        )
    base = next(row for row in output if row["k"] == 3)
    # Midpoint of the budget interval compatible with floor(budget/bytes)=53.
    budget = args.budget_bytes
    if budget is None:
        budget = int((base["reported"] + 0.5) * base["snapshot_bytes"])
    for row in output:
        for mode in ("snapshot", "compact"):
            row[mode + "_capacity"] = min(row["offered"], budget // row[mode + "_bytes"])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "admission.json").write_text(
        json.dumps(
            dict(
                budget_bytes=budget,
                calibration="k3 midpoint" if args.budget_bytes is None else "supplied",
                target_kv_bytes_per_token=kv_bytes_per_token(CHONK),
                draft_kv_bytes_per_token=draft_per_token,
                rows=output,
            ),
            indent=2,
        )
        + "\n"
    )
    fig, ax = plt.subplots(figsize=(7.2, 4))
    for key, style, label in (
        ("reported", "o-", "Yu’s November 9 proxy"),
        ("snapshot_capacity", "s--", "Snapshot model"),
        ("compact_capacity", "^:", "Compact model (conditional)"),
    ):
        ax.plot([r["k"] for r in output], [r[key] for r in output], style, label=label)
    ax.set(
        xlabel="Draft length k",
        ylabel="Requests admitted (64 offered)",
        xticks=[3, 4, 5, 7],
        ylim=(0, 68),
    )
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(args.output / "admission.png", dpi=170)


if __name__ == "__main__":
    main()
