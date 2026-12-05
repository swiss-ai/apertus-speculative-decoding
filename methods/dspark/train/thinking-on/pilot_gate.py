"""Admit the job, checkpoints, request contract and sealed output of one native pilot."""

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


CLARIDEN_IMAGE = "f5fc017ff794fa8d80b73dd9a788028a1872dbfc2e21c0de043fb7738c11a0b5"


def admit(
    campaign, generation, revision, allowed_jobs, pilot_root="pilots", image_sha256=CLARIDEN_IMAGE
):
    pilot = campaign / pilot_root / revision
    ready = json.loads((pilot / "READY.json").read_text())
    job = str(ready["job"])
    if job not in allowed_jobs or (generation / "REVISION").read_text().strip() != revision:
        raise ValueError("pilot job or generation revision differs from the admitted campaign")
    probes = list(pilot.glob(f"native-probe-{job}-*.json"))
    if len(probes) != 1:
        raise ValueError("no unique same-job native rendering and completion probe")
    modes = json.loads(probes[0].read_text())
    launch = pilot / ("launch-" + job)
    record = dict(line.split("=", 1) for line in (launch / "run.txt").read_text().splitlines())
    checks = {
        "launch": record["git"] == revision and record["job"] == job and record["mode"] == "pilot",
        "generation_client": file_hash(
            generation / "methods/dspark/train/thinking-on/regenerate.py"
        )
        == ready["client_sha256"],
        "native_modes": len(modes) == 2
        and {r["mode"] for r in modes} == {False, True}
        and modes[0]["prompt_ids"] != modes[1]["prompt_ids"]
        and all(
            set(r["checks"]) == {"native", "same_tokens", "correct", "reasoning", "finish"}
            and all(v is True for v in r["checks"].values())
            for r in modes
        ),
        "input": file_hash(campaign / "source/prompts/parts/part-000.jsonl")
        == ready["source_sha256"],
        "coverage": ready["limit"] == ready["conversations"] == 192
        and ready["expected_turns"] == ready["accounted_turns"],
        "mode": ready["mode"] == "on" and ready["context_length"] == 262144,
        "teacher": ready["model_revision"] == "aeba489e0809b4d72f8fc69701af66cd545f7ec3",
        "sampling": ready["sampling"]
        == {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_tokens": 8192},
        "image": record["image_sha256"] == ready["image_sha256"] == image_sha256,
        "template": ready["template_sha256"]
        == "d23af2850029e9df88bb017e06e0c14a0462604588f1dbe4f519cdfac3e260e0",
        "output": bool(ready["attempts"])
        and {p.name for p in pilot.glob("attempt-*.jsonl")} == set(ready["attempts"])
        and all(
            (pilot / n).stat().st_size == v["bytes"] and file_hash(pilot / n) == v["sha256"]
            for n, v in ready["attempts"].items()
        ),
    }
    if not all(checks.values()):
        raise ValueError(f"pilot failed acceptance checks: {checks}")
    files = {
        str(p.relative_to(pilot)): file_hash(p)
        for p in [
            probes[0],
            launch / "runtime-sha256.txt",
            launch / "run.txt",
            launch / "environment.toml",
            launch / "serve-command.txt",
        ]
    }
    return {
        "revision": revision,
        "job": job,
        "checks": checks,
        "ready_sha256": file_hash(pilot / "READY.json"),
        "launch_and_probe_sha256": files,
        "fingerprint": {
            k: ready[k]
            for k in (
                "contract",
                "client_sha256",
                "source_sha256",
                "template_sha256",
                "model_revision",
                "image_sha256",
                "sampling",
                "covered_ids_sha256",
            )
        },
        "completion_tokens": ready["completion_tokens"],
        "rows": ready["rows"],
        "conversations": ready["conversations"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("generation", type=Path)
    parser.add_argument("revision")
    parser.add_argument("job")
    args = parser.parse_args()
    print(json.dumps(admit(args.campaign, args.generation, args.revision, {args.job})))
