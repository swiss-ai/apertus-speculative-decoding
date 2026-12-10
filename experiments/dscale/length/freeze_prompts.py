"""Freeze one fresh, archive-disjoint prompt split for both Qwen3 targets."""

import argparse
import hashlib
import json
from pathlib import Path

from apertus_eagle.contract import load_contract
from apertus_eagle.generate_targets import render_row
from transformers import AutoTokenizer

MODELS = ("4b", "8b")
GSM, HUMAN = WORKLOADS = ("math-gsm8k", "probe-humaneval")
SPLIT_COUNTS = {"development": 32, "confirmation": 48}
SEED = 20261210
MAX_TOKENS = 512
SOURCES = {
    GSM: {
        "repository": "openai/gsm8k",
        "revision": "740312add88f781978c0658806c59bc2815b9866",
        "split": "main/test",
        "sha256": "752adc99f23132275139f1f7be57126b08735a55daf0c56859ee6df70abafbac",
        "rows": 1319,
    },
    HUMAN: {
        "repository": "RedHatAI/speculator_benchmarks",
        "revision": "2ae86affa2cb97a972b7fc681dd51c04fbff083e",
        "file": "HumanEval.jsonl",
        "sha256": "1d49078ba3e2b196b9344535bef34a43021f038fad9561d6ee7c53450609a6a2",
        "rows": 164,
    },
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def token_digest(ids):
    return sha(json.dumps(ids).encode())


def read_jsonl(path):
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(path, rows):
    with path.open("x") as file:
        for row in rows:
            file.write(json.dumps(row) + "\n")


def source_rows(workload, path):
    spec = SOURCES[workload]
    raw = path.read_bytes()
    if sha(raw) != spec["sha256"]:
        raise ValueError(f"{workload} source checksum mismatch")
    candidates = {}
    for index, line in enumerate(raw.splitlines()):
        row = json.loads(line)
        if workload == GSM:
            text = row["question"]
            task_id = f"openai/gsm8k/main/test/{index}"
            legacy = f"{GSM}-{sha(f'workload-coverage-v1:{text}'.encode())[:12]}"
        else:
            text = row["prompt"]
            task_id = row["task_id"]
            if task_id != f"HumanEval/{index}":
                raise ValueError("HumanEval row number differs from the upstream task ID")
            legacy = f"{HUMAN}-{index:02d}"
        candidates[task_id] = {
            "id": task_id,
            "legacy_id": legacy,
            "workload": workload,
            "messages": [{"role": "user", "content": text}],
            "max_tokens": MAX_TOKENS,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    if len(candidates) != spec["rows"]:
        raise ValueError(f"{workload} source rows missing or task IDs repeated")
    return candidates


def verify_tokenizer(contract, tokenizer_root):
    for name, key in (
        ("tokenizer.json", "tokenizer_json_sha256"),
        ("tokenizer_config.json", "tokenizer_config_sha256"),
    ):
        expected = contract["source"].get(key)
        if expected is None and name == "tokenizer.json":
            expected = contract["target"]["identity"]["tokenizer_sha256"]
        if expected is None or sha((tokenizer_root / name).read_bytes()) != expected:
            raise ValueError(f"unverified tokenizer: {tokenizer_root / name}")


def archive_exclusions(archive, runtime, tasks):
    archive_ids, archive_digests = set(), set()
    source_by_content = {
        (workload, row["messages"][0]["content"]): row
        for workload, candidates in tasks.items()
        for row in candidates.values()
    }
    provenance = json.loads(Path("results/dscale/beverin-797744/provenance.json").read_text())
    for model, (contract, tokenizer) in runtime.items():
        spec = provenance["target_trajectory_manifests"][model]
        manifest = archive / spec["path"]
        if sha(manifest.read_bytes()) != spec["sha256"]:
            raise ValueError(f"archived trajectory manifest changed for {model}")
        folder = archive / "inputs" / model
        for line in manifest.read_text().splitlines():
            expected, relative = line.split("  ", 1)
            is_input = (
                relative.startswith("captures/") or relative == "inputs/corpus-measured.jsonl"
            )
            if is_input and sha((folder / relative).read_bytes()) != expected:
                raise ValueError(f"archived trajectory input changed: {model}/{relative}")
        rows = read_jsonl(folder / "inputs/corpus-measured.jsonl")
        captures = {}
        for file in sorted((folder / "captures").glob("shard-*.json")):
            for case in json.loads(file.read_text())["cases"]:
                if case["id"] in captures:
                    raise ValueError(f"duplicate archived capture: {case['id']}")
                captures[case["id"]] = case["prompt_ids_sha256"]
        for workload in WORKLOADS:
            workload_rows = [row for row in rows if row["workload"] == workload]
            if len(workload_rows) != 32:
                raise ValueError(f"unexpected archived workload size: {model}/{workload}")
            for row in workload_rows:
                source = source_by_content[(workload, row["messages"][0]["content"])]
                if row["messages"] != source["messages"] or row["id"] != source["legacy_id"]:
                    raise ValueError(f"archived prompt does not match pinned source ID {row['id']}")
                if row["chat_template_kwargs"] != source["chat_template_kwargs"]:
                    raise ValueError(f"archived thinking setting differs at {row['id']}")
                rendered = token_digest(render_row(contract, tokenizer, row))
                if rendered != captures[row["id"]]:
                    raise ValueError(f"archived rendered digest differs at {row['id']}")
                archive_ids.add(source["id"])
                archive_digests.add(rendered)
    return archive_ids, archive_digests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--gsm8k", type=Path, required=True)
    parser.add_argument("--humaneval", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tasks = {GSM: source_rows(GSM, args.gsm8k), HUMAN: source_rows(HUMAN, args.humaneval)}
    runtime = {}
    for model in MODELS:
        contract = load_contract(f"targets/qwen3-{model}/contract.json")
        checkpoint = Path(contract["source"]["authorized_checkpoint"])
        verify_tokenizer(contract, checkpoint)
        runtime[model] = contract, AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    archived_ids, archived_digests = archive_exclusions(args.archive, runtime, tasks)
    manifest = {
        "seed": SEED,
        "rank": "sha256(UTF-8 decimal seed, colon, source task ID)",
        "sources": SOURCES,
        "archive_task_ids_excluded": len(archived_ids),
        "archive_rendered_digests_excluded": len(archived_digests),
        "splits": {split: {model: {} for model in MODELS} for split in SPLIT_COUNTS},
        "task_ids": {split: {} for split in SPLIT_COUNTS},
    }
    eligibility = []
    selected = {}
    fresh_digests = set()
    for workload, candidates in tasks.items():
        ordered = sorted((sha(f"{SEED}:{task_id}".encode()), task_id) for task_id in candidates)
        selected[workload] = []
        for rank, task_id in ordered:
            row = candidates[task_id]
            ids = {
                model: render_row(contract, tokenizer, row)
                for model, (contract, tokenizer) in runtime.items()
            }
            digests = {model: token_digest(value) for model, value in ids.items()}
            render_keys = set(digests.values())
            if task_id in archived_ids:
                status = "archived_task"
            elif render_keys & archived_digests:
                status = "archived_rendering"
            elif render_keys & fresh_digests:
                status = "duplicate_rendering"
            else:
                fresh_digests.update(render_keys)
                count = len(selected[workload])
                status = (
                    "development"
                    if count < SPLIT_COUNTS["development"]
                    else "confirmation"
                    if count < sum(SPLIT_COUNTS.values())
                    else "eligible_unselected"
                )
                if status in SPLIT_COUNTS:
                    selected[workload].append((row, ids, digests, status))
            eligibility.append(
                {
                    "task_id": task_id,
                    "workload": workload,
                    "seeded_rank": rank,
                    "rendered_sha256": digests,
                    "status": status,
                }
            )
        if len(selected[workload]) != sum(SPLIT_COUNTS.values()):
            raise ValueError(f"insufficient archive-disjoint {workload} tasks")
    args.output.mkdir(mode=0o750)
    for split, expected in SPLIT_COUNTS.items():
        for workload, choices in selected.items():
            rows = [value for value in choices if value[-1] == split]
            if len(rows) != expected:
                raise ValueError(f"unexpected number of prompts in {split}/{workload}")
            manifest["task_ids"][split][workload] = [row["id"] for row, _, _, _ in rows]
            for model in MODELS:
                output = args.output / split / model / f"{workload}.jsonl"
                output.parent.mkdir(exist_ok=True, parents=True)
                write_jsonl(output, ({**row, "prompt_ids": ids[model]} for row, ids, _, _ in rows))
                manifest["splits"][split][model][workload] = [
                    digests[model] for _, _, digests, _ in rows
                ]
    write_jsonl(args.output / "source-eligibility.jsonl", eligibility)
    with (args.output / "manifest.json").open("x") as file:
        json.dump(manifest, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
