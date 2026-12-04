"""Re-form cohorts after omitting each held-out prompt, leaving training fixed."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from dvl import predictor
from fit import evaluate, split_rows


def committed_gain(counts, policy):
    return (counts["steps"] + counts[policy]) / (counts["steps"] + counts["dvl"]) - 1


def run(path):
    checkpoint = torch.load(path / "predictor.pt", map_location="cpu", weights_only=True)
    net = predictor()
    net.load_state_dict(checkpoint["model"])
    net.eval()
    split = json.loads((path / "prompt-split.json").read_text())
    primary = json.loads((path / "comparison.json").read_text())["holdout"]
    result = {}
    for w, partitions in split.items():
        streams = {}
        for digest in partitions["test"]:
            with np.load(path / w / f"trace-{digest}.npz") as row:
                if len(row["labels"]):
                    streams[digest] = row["features"], row["labels"]
        keys = sorted(streams)
        reference = primary[w]["counts"]
        repeats = []
        for omit in [None, *keys]:
            retained = [key for key in keys if key != omit]
            comparison = evaluate(
                net, checkpoint["mean"], checkpoint["std"], {w: split_rows(streams, retained)}
            )
            counts = comparison[w]["counts"]
            if omit is None:
                replay_delta = {k: counts[k] - v for k, v in reference.items() if counts[k] != v}
            else:
                repeats.append(
                    {
                        "steps": counts["steps"],
                        **{
                            p: committed_gain(counts, p)
                            for p in ("oracle", "ranked", "dcut_at_8", "uniform")
                        },
                    }
                )
        result[w] = {
            "eligible_prompts": len(keys),
            "full_set_replay_count_differences_vs_primary": replay_delta,
            "leave_one_out": repeats,
            "oracle_gain_range": [
                min(x["oracle"] for x in repeats),
                max(x["oracle"] for x in repeats),
            ],
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    with args.output.open("x") as out:
        json.dump(run(args.run), out, indent=2, allow_nan=False)
        out.write("\n")
