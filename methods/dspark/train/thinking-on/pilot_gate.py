"""Admit only the sealed native pilot from the immutable generation checkout."""

import argparse
import hashlib
import json
from pathlib import Path


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def admit(campaign, generation, revision):
    pilot = campaign / "pilots" / revision
    ready = json.loads((pilot / "READY.json").read_text())
    probes = list(pilot.glob("native-probe-{}-*.json".format(ready["job"])))
    if len(probes) != 1:
        raise ValueError("no unique same-job native rendering and completion probe")
    modes = json.loads(probes[0].read_text())
    checks = {
        "generation_client": file_hash(
            generation / "methods/dspark/train/thinking-on/regenerate.py"
        )
        == ready["client_sha256"],
        "native_modes": {r["mode"] for r in modes} == {False, True}
        and all(all(r["checks"].values()) for r in modes),
        "input": file_hash(campaign / "source/prompts/parts/part-000.jsonl")
        == ready["source_sha256"],
        "coverage": ready["limit"] == ready["conversations"] == 192
        and ready["expected_turns"] == ready["accounted_turns"],
        "mode": ready["mode"] == "on" and ready["context_length"] == 262144,
        "teacher": ready["model_revision"] == "aeba489e0809b4d72f8fc69701af66cd545f7ec3",
        "output": bool(ready["attempts"])
        and {p.name for p in pilot.glob("attempt-*.jsonl")} == set(ready["attempts"])
        and all(
            (pilot / n).stat().st_size == v["bytes"] and file_hash(pilot / n) == v["sha256"]
            for n, v in ready["attempts"].items()
        ),
    }
    if not all(checks.values()):
        raise ValueError(f"pilot failed acceptance checks: {checks}")
    return {
        "revision": revision,
        "job": ready["job"],
        "checks": checks,
        "ready_sha256": file_hash(pilot / "READY.json"),
        "completion_tokens": ready["completion_tokens"],
        "rows": ready["rows"],
        "conversations": ready["conversations"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("generation", type=Path)
    parser.add_argument("revision")
    args = parser.parse_args()
    print(json.dumps(admit(args.campaign, args.generation, args.revision)))
