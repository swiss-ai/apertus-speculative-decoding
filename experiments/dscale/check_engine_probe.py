"""Check greedy identity and genuine ragged execution from the engine probe."""

import argparse
import json
from pathlib import Path


def summarize(run):
    result = {}
    for target in ("4b", "8b"):
        probe = [run / f"{target}-{arm}.json" for arm in ("plain", "spec")]
        if not all(path.exists() for path in probe):
            result[target] = {"greedy_exact": False, "ragged_forward": False, "incomplete": True}
            continue
        plain, spec = [json.loads(path.read_text()) for path in probe]
        if any(
            plain[key] != spec[key] for key in ("engine", "torch", "gpu", "target", "prompt_sha256")
        ):
            raise ValueError(f"plain and speculative probe identities differ for {target}")
        if plain.get("step_gpu_ids") != spec.get("step_gpu_ids"):
            raise ValueError(f"probe arms used different allocated GPUs for {target}")
        reference = plain["measurements"][0]
        summary = {}
        for arm in spec["measurements"]:
            width = arm["width"]
            matches = sum(
                x == y for x, y in zip(arm["token_sha256"], reference["token_sha256"], strict=True)
            )
            full = [
                row
                for row in arm["raw_steps"]
                if not row["prefill"]
                and len(row["scheduled"]) == 8
                and sum(row["scheduled"]) == width * 8
            ]
            summary[width] = {
                "draft_shape": [8, 15],
                "executed_slots": width * 8,
                "c8_steps": len(full),
                "matching_prompts": matches,
                "prompt_count": len(arm["token_counts"]),
                "ragged_steps": sum(len(set(row["scheduled"])) > 1 for row in full),
            }
        if summary.keys() != {1, 8, 16}:
            raise ValueError(f"the probe omitted a planned width for {target}")
        result[target] = {
            "greedy_exact": all(
                s["matching_prompts"] == s["prompt_count"] for s in summary.values()
            ),
            "ragged_forward": summary[8]["ragged_steps"] > 0,
            "engine": spec["engine"],
            "gpu": spec["gpu"],
            "widths": summary,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x") as file:
        json.dump(summarize(args.run), file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
