"""Reconcile scheduled verification positions against the live vLLM request counters."""

import argparse
import json
import re
from pathlib import Path


def read(path, depth):
    drafts = totals = accepted = 0
    attempted_positions = [0] * depth
    accepted_positions = [0] * depth
    for line in path.read_text().splitlines():
        key = line.partition("{")[0]
        if not key.startswith("vllm:spec_decode_") or not key.endswith("_total"):
            continue
        count = int(float(line.rsplit(" ", 1)[1]))
        if key == "vllm:spec_decode_num_drafts_total":
            drafts += count
        elif key == "vllm:spec_decode_num_draft_tokens_total":
            totals += count
        elif key == "vllm:spec_decode_num_accepted_tokens_total":
            accepted += count
        elif key in (
            "vllm:spec_decode_num_draft_tokens_per_pos_total",
            "vllm:spec_decode_num_accepted_tokens_per_pos_total",
        ):
            pos = int(re.search(r'position="(\d+)"', line)[1])
            target = accepted_positions if "accepted_tokens" in key else attempted_positions
            target[pos] += count
    return (drafts, totals, accepted, *attempted_positions, *accepted_positions)


def report(before, after, depth):
    drafts, attempted, accepted, *positions = [
        b - a for a, b in zip(read(before, depth), read(after, depth), strict=True)
    ]
    if min(drafts, attempted, accepted, *positions) < 0:
        raise ValueError("Speculative counters decreased during the cell")
    offered, taken = positions[:depth], positions[depth:]
    if not (drafts > 0 and offered[-1] > 0 and accepted > 0):
        raise ValueError("No observed verification at the configured depth")
    if attempted != sum(offered) or accepted != sum(taken):
        raise ValueError("Position counters disagree with total draft/acceptance counters")

    def histogram(sequence):
        upper = [drafts, *sequence, 0]
        result = [a - b for a, b in zip(upper[:-1], upper[1:], strict=True)]
        if min(result) < 0:
            raise ValueError("Invalid prefix histogram")
        return result

    if any(a > b for a, b in zip(taken, offered, strict=True)):
        raise ValueError("An accepted position was never offered")
    return dict(
        policy="static",
        configured_depth=depth,
        draft_events=drafts,
        verified_draft_tokens=attempted,
        accepted_tokens=accepted,
        verified_depth_histogram=histogram(offered),
        accepted_depth_histogram=histogram(taken),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cell", type=Path)
    cli.add_argument("--depth", type=int, required=True, choices=(1, 2, 3, 5, 7))
    args = cli.parse_args()
    result = report(args.cell / "before.prom", args.cell / "after.prom", args.depth)
    with (args.cell / "depth.json").open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
