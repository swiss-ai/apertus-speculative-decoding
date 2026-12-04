"""Recheck every sealed part against its frozen input before training."""

import argparse
import collections
import hashlib
import json
from pathlib import Path

from regenerate import digest, load_prompts, read_attempts, verify_ready


def build(campaign):
    source = campaign / "source/prompts"
    hashes = dict(line.strip().split()[::-1] for line in (source / "SHA256SUMS").read_text().splitlines())
    total = collections.Counter()
    runtime = None
    parts = []
    next_id = 0
    for part in range(256):
        stem = f"part-{part:03d}"
        input_file = source / f"parts/{stem}.jsonl"
        folder = campaign / "parts" / stem
        ready = verify_ready(folder, input_file)
        fingerprint = {k: ready[k] for k in ("model_revision", "sampling", "mode", "template_sha256",
                                              "client_sha256", "context_length", "image_sha256")}
        if runtime is None:
            runtime = fingerprint
        if (fingerprint != runtime or ready["limit"] is not None
                or ready["source_sha256"] != hashes[f"parts/{stem}.jsonl"]):
            raise ValueError(f"inconsistent generation or input for {stem}")
        counts = collections.Counter()
        prompts = load_prompts(input_file, None, counts)
        expected = {k: sum(t["role"] == "user" for t in v) for k, v in prompts.items()}
        done, results = read_attempts(folder, expected, ready["contract"])
        id_digest = hashlib.sha256(("\n".join(sorted(done)) + "\n").encode()).hexdigest()
        keys = [f"opb-{i:07d}" for i in range(next_id, next_id + len(prompts))]
        if (list(prompts) != keys or done != set(expected) or ready["covered_ids_sha256"] != id_digest
                or len(done) != ready["conversations"] or sum(expected.values()) != results["accounted_turns"]
                or counts["literal_user_turns"] - counts["empty_user_turns"] != results["accounted_turns"]
                or any(v != ready.get(k, 0) for k, v in (results | counts).items())):
            raise ValueError(f"population or turn coverage changed in {stem}")
        next_id += len(done)
        counts.update(results)
        maximum = counts.pop("max_rendered_prompt_tokens")
        total.update(counts)
        total["max_rendered_prompt_tokens"] = max(total["max_rendered_prompt_tokens"], maximum)
        parts.append({"part": part, "source_sha256": ready["source_sha256"], "ready_sha256": digest(folder/"READY.json"),
                      "attempts": ready["attempts"], "first_id": keys[0], "last_id": keys[-1],
                      "covered_ids_sha256": id_digest, "conversations": len(done), **counts})
    if next_id != 1358781:
        raise ValueError(f"unexpected population {next_id}")
    return {"conversations": next_id, "parts": parts, "runtime": runtime, "totals": total,
            "source_manifest_sha256": digest(source / "SHA256SUMS"),
            "historic_turn_indexing": "Consecutive regeneration indices over nonempty human/user turns, as in Speculators 7046ac6."}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("campaign", type=Path)
    args = ap.parse_args()
    result = build(args.campaign)
    final = args.campaign / "coverage.json"
    content = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if final.exists():
        if final.read_text() != content:
            raise ValueError("existing full-coverage record differs from regenerated evidence")
    else:
        staging = args.campaign / "coverage.json.tmp"
        staging.write_text(content)
        staging.replace(final)
    print(json.dumps({"conversations": result["conversations"], "sha256": digest(final), **result["totals"]}))
