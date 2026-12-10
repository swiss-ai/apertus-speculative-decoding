"""Check greedy identity and genuine ragged execution from the engine probe."""

import argparse
import json
from itertools import zip_longest
from pathlib import Path

from engine_probe import digest, visible_tokens
from profile_audit import runtime_record


def first_mismatch(left, right):
    """Use one-based output token positions so the first generated token is one."""
    return next((i for i, (a, b) in enumerate(zip_longest(left, right), 1) if a != b), None)


def token_comparison(plain, ragged, full, eos):
    def eos_at(tokens):
        return next((i for i, token in enumerate(tokens, 1) if token in eos), None)

    return [
        {
            "prompt_index": i,
            "plain_first_eos": eos_at(a),
            "ragged_first_eos": eos_at(b),
            "full_first_eos": eos_at(c),
            "plain_vs_ragged_first_difference": first_mismatch(a, b),
            "plain_vs_full_first_difference": first_mismatch(a, c),
            "ragged_vs_full_first_difference": first_mismatch(b, c),
        }
        for i, (a, b, c) in enumerate(zip(plain, ragged, full, strict=True))
    ]


def natural_hashes(row, eos):
    if "visible_token_sha256" in row:
        return row["visible_token_sha256"]
    if "token_ids" in row:
        return [digest(visible_tokens(tokens, eos)) for tokens in row["token_ids"]]
    return None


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
        if plain.get("gpu_uuid") != spec.get("gpu_uuid"):
            raise ValueError(f"probe arms used different physical GPUs for {target}")
        reference = plain["measurements"][0]
        summary = {}
        natural = {}
        eos = plain.get("eos_token_ids", [])
        expected_natural = natural_hashes(reference, eos)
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
            arm_natural = natural_hashes(arm, eos)
            if expected_natural is not None and arm_natural is not None:
                natural[width] = sum(
                    a == b for a, b in zip(expected_natural, arm_natural, strict=True)
                )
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
        if spec.get("gpu_uuid") and (run / "image.sha256").exists():
            result[target]["runtime"] = runtime_record(run, target, spec)
        if natural.keys() == summary.keys():
            result[target]["natural_stop_matching_prompts"] = natural
            result[target]["natural_stop_exact"] = all(
                matches == summary[width]["prompt_count"] for width, matches in natural.items()
            )
        measures = {row["width"]: row for row in spec["measurements"]}
        ragged, full = measures[8], measures[16]
        result[target]["ragged_vs_full_matching_prompts"] = sum(
            a == b for a, b in zip(ragged["token_sha256"], full["token_sha256"], strict=True)
        )
        if all("token_ids" in row for row in (reference, ragged, full)):
            result[target]["token_comparison"] = token_comparison(
                reference["token_ids"],
                ragged["token_ids"],
                full["token_ids"],
                plain["eos_token_ids"],
            )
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
