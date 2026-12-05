"""Compare two sealed, matched thinking-on teacher pilots without exporting token records."""

import argparse
import collections
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from match_training import EOS
from regenerate import (
    MAX_CONTEXT,
    MODEL_REVISION,
    SAMPLING,
    digest,
    load_prompts,
    read_attempts,
    verify_ready,
)

CLARIDEN_READY_SHA256 = "cee28244c40bdb00315e47064a881ae0ed9a9bc43be7f358287ee7f254612288"
BEVERIN_SETTINGS = ("native_model_sha256", "tokenizer_sha256", "model_config_sha256")
TEACHER_SETTINGS = (
    "model_revision",
    "source_sha256",
    "template_sha256",
    "sampling",
    "limit",
    "mode",
    "context_length",
)
SAME_SETTINGS = (*TEACHER_SETTINGS, "covered_ids_sha256")
OUTCOMES = {
    (True, True): "both",
    (True, False): "clariden_only",
    (False, True): "beverin_only",
    (False, False): "neither",
}
FLAGS = (
    "generated",
    "inner_open",
    "inner_closed",
    "capped",
    "incomplete",
    "unclean_ancestor",
    "row_training_filters",
)


def verify_identity(receipt):
    fields = (*TEACHER_SETTINGS, "image_sha256", "client_sha256")
    if any(k in receipt for k in BEVERIN_SETTINGS):
        fields += BEVERIN_SETTINGS
    declared = {k: receipt[k] for k in fields}
    contract = hashlib.sha256(json.dumps(declared, sort_keys=True).encode()).hexdigest()
    if contract != receipt["contract"]:
        raise ValueError("declared pilot identity differs from the attempt contract")


def read_pilot(folder, part):
    receipt = verify_ready(folder, part)
    verify_identity(receipt)
    if (
        receipt["limit"],
        receipt["mode"],
        receipt["model_revision"],
        receipt["sampling"],
        receipt["context_length"],
    ) != (192, "on", MODEL_REVISION, SAMPLING, MAX_CONTEXT):
        raise ValueError("pilot differs from the native thinking-on protocol")
    prompts = load_prompts(part, receipt["limit"])
    lengths = {key: sum(t["role"] == "user" for t in turns) for key, turns in prompts.items()}
    done, counts = read_attempts(folder, lengths, receipt["contract"])
    expected_digest = hashlib.sha256(("\n".join(sorted(done)) + "\n").encode()).hexdigest()
    if (
        len(done) != 192
        or done != set(prompts)
        or len(done) != receipt["conversations"]
        or expected_digest != receipt["covered_ids_sha256"]
        or any(value != receipt.get(key, 0) for key, value in counts.items())
    ):
        raise ValueError("sealed rows differ from source coverage or counters")
    records = {}
    for filename in sorted(receipt["attempts"]):
        with (folder / filename).open("rb") as stream:
            for line in stream:
                if line.endswith(b"\n"):
                    item = json.loads(line)
                    records[item["primary_id"]] = item["rows"]
    return receipt, records


def properties(row):
    if row["status"] not in ("generated", "context_exhausted", "context_blocked_ancestor"):
        raise ValueError("unknown teacher status")
    generated = row["status"] == "generated"
    values = {"generated": generated, "unclean_ancestor": row["ancestor_incomplete"]}
    tokens = 0
    if generated:
        ids, p = row["input_ids"], row["prompt_tokens"]
        if not 0 < p < len(ids):
            raise ValueError("invalid completion boundary")
        tokens = len(ids) - p
        values.update(
            inner_open=row["reasoning_started"],
            inner_closed=row["reasoning_finished"],
            capped=row["finish_reason"] == "length",
            incomplete=not row["answer_complete"],
            row_training_filters=(
                row["answer_complete"]
                and not row["ancestor_incomplete"]
                and ids[-1] in EOS
                and len(ids) <= 8192
            ),
        )
    return {flag: bool(values.get(flag, False)) for flag in FLAGS}, tokens


def paired_rows(left, right):
    if left.keys() != right.keys():
        raise ValueError("unpaired conversation population")
    outcomes = {name: dict.fromkeys(OUTCOMES.values(), 0) for name in FLAGS}
    coverage = collections.Counter(
        dict.fromkeys(
            (
                "same_history_exact_completions",
                "same_history_exact_prompt_tokens",
                "first_turn_exact_prompt_tokens",
                "both_generated_with_verified_seeds",
                "same_history_turns",
                "clariden_completion_tokens",
                "beverin_completion_tokens",
                "conversations",
                "turns",
            ),
            0,
        )
    )
    for key, first in left.items():
        same_history = True
        for turn, (a, b) in enumerate(zip(first, right[key], strict=True)):
            if a["id"] != b["id"] or a["id"] != f"{key}_gen{turn}":
                raise ValueError("unpaired turn")
            af, a_tokens = properties(a)
            bf, b_tokens = properties(b)
            for flag in FLAGS:
                outcomes[flag][OUTCOMES[af[flag], bf[flag]]] += 1
            coverage["turns"] += 1
            coverage["clariden_completion_tokens"] += a_tokens
            coverage["beverin_completion_tokens"] += b_tokens
            seed = int.from_bytes(hashlib.sha256(f"{key}/{turn}".encode()).digest()[:4], "big") >> 1
            for r, f in ((a, af), (b, bf)):
                cap = min(SAMPLING["max_tokens"], MAX_CONTEXT - r["prompt_tokens"])
                if f["generated"] and (r["seed"] != seed or r["max_tokens"] != cap):
                    raise ValueError("wrong turn seed or native context cap")
            coverage["both_generated_with_verified_seeds"] += af["generated"] and bf["generated"]
            if same_history:
                coverage["same_history_turns"] += 1
                if a["status"] != b["status"] or a["prompt_tokens"] != b["prompt_tokens"]:
                    raise ValueError(
                        "different native prompt length or status on identical history"
                    )
                if af["generated"]:
                    p = a["prompt_tokens"]
                    if a["input_ids"][:p] != b["input_ids"][:p]:
                        raise ValueError("different native prompt tokens on identical history")
                    coverage["same_history_exact_prompt_tokens"] += 1
                    coverage["first_turn_exact_prompt_tokens"] += turn == 0
                    same_history = a["input_ids"][p:] == b["input_ids"][p:]
                    coverage["same_history_exact_completions"] += same_history
        coverage["conversations"] += 1
    return {"coverage": dict(coverage), "turn_flags": outcomes}


def compare(clariden, beverin, part):
    first, a = read_pilot(clariden, part)
    second, b = read_pilot(beverin, part)
    if any(first[k] != second[k] for k in SAME_SETTINGS):
        raise ValueError(
            "teacher, source, template, sampling or coverage differs between platforms"
        )
    if digest(clariden / "READY.json") != CLARIDEN_READY_SHA256:
        raise ValueError("expected revised Clariden pilot 4107741")
    if first["image_sha256"] == second["image_sha256"]:
        raise ValueError("expected distinct accelerator image digests")
    script_dir = Path(__file__).resolve().parent
    certifier = script_dir.parents[1] / "beverin/teacher-certify.py"
    reference = clariden / "launch-4107741/runtime-sha256.txt"
    subprocess.run(
        [
            sys.executable,
            certifier,
            part,
            beverin,
            "--reference-runtime",
            reference,
            "--job",
            second["job"],
            "--verify-only",
        ],
        env={**os.environ, "PYTHONPATH": str(script_dir)},
        check=True,
    )
    output = paired_rows(a, b)
    output["common_settings"] = {k: first[k] for k in SAME_SETTINGS}
    output["runs"] = {}
    for platform, receipt, folder in (("clariden", first, clariden), ("beverin", second, beverin)):
        output["runs"][platform] = {
            k: receipt[k]
            for k in (
                "job",
                "client_sha256",
                "image_sha256",
                "completion_tokens",
                "previously_done",
                "generation_seconds_this_attempt",
                "seconds_this_attempt",
            )
        } | {"ready_sha256": digest(folder / "READY.json")}
        if receipt["previously_done"] == 0:
            output["runs"][platform]["generation_tokens_per_second"] = (
                receipt["completion_tokens"] / receipt["generation_seconds_this_attempt"]
            )
    output["runs"]["beverin"]["pilot_complete_sha256"] = digest(beverin / "PILOT_COMPLETE.json")
    output["runs"]["beverin"].update({k: second[k] for k in BEVERIN_SETTINGS})
    return output


def publish(path, result):
    payload = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        output.write(payload)
    try:
        os.link(temporary, path)
    except FileExistsError:
        if path.read_text() != payload:
            raise ValueError(f"existing pilot comparison differs at {path}") from None
    finally:
        temporary.unlink()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("clariden_pilot", "beverin_pilot", "source_part", "new_aggregate"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    result = compare(args.clariden_pilot, args.beverin_pilot, args.source_part)
    publish(args.new_aggregate, result)
