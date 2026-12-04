"""Paired DSpark screen and confirmation for Apertus 8B TP1 and 70B TP4."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import shlex
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from .workloads import file_sha256, load_prompts

REPO = Path(__file__).resolve().parents[2]
SUITE = REPO / "experiments/task-speed/suite.yaml"
REFERENCE = "results/8b/k-headline/controlled-20261122T172956Z/corpus-manifest.json"
SLICES = ("math-gsm8k", "probe-humaneval", "multi-turn", "chat", "summarization", "lang-deu")
SAMPLED = SLICES[:2]
HIGH_LOAD = ("math-gsm8k", "chat")
LOADS = (1, 32)
MODES = ("off", "on")
SEEDS = (11, 29, 47)
HEADS = {"8b": ("think-off", "think-on"), "70b": ("think-off",)}
MATCHED_HEADS = ("think-off", "on-only", "mixed")
BLOCKS = {"smoke": 1, "screen": 2, "confirm": 5, "matched": 2}
COUNTS = {"smoke": 2, "screen": 8, "confirm": 24, "matched": 24}
K_VALUES = (3, 7)
PREFERENCE = 0.95
NUMBER = r"[+-]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:/\d+(?:\.\d+)?)?"
MARKED = re.compile(r"\\(?:boxed|fbox)\{([^{}]+)\}|####\s*([^\n]+)", re.IGNORECASE)
FINAL_LINE = re.compile(r"(?i)\b(?:final answer|answer is|answer\s*:|therefore|thus)\b")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def write_json(path: Path, data: Any) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")


def write_jsonl(path: Path, rows: Any) -> None:
    with path.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def gsm8k_answer(final: str) -> str | None:
    """Extract a numerical answer from the emitted final channel."""
    if not final.strip():
        return None
    latex_fraction = r"\\(?:dfrac|tfrac|frac)\{(" + NUMBER + r")\}\{(" + NUMBER + r")\}"
    final = re.sub(latex_fraction, r"\1/\2", final)
    final = final.replace("−", "-")
    marked = list(MARKED.finditer(final))
    # Prefer explicit answer markers. A model can also give an unmarked number
    # on the final line, or a sentence ending in the answer.
    lines = [line for line in final.splitlines() if re.search(NUMBER, line)]
    if not lines:
        return None
    if marked:
        answer = next(group for group in marked[-1].groups() if group is not None)
    else:
        declared = list(FINAL_LINE.finditer(final))
        answer = final[declared[-1].end() :].partition("\n")[0] if declared else lines[-1]
        if not re.search(NUMBER, answer):
            answer = lines[-1]
    values = re.findall(NUMBER, answer)
    if not values:
        return None
    text = values[-1].replace(",", "")
    if "/" in text:
        numerator, denominator = map(Decimal, text.split("/"))
        return str((numerator / denominator).normalize()) if denominator else None
    return str(Decimal(text).normalize())


def freeze(args: argparse.Namespace) -> None:
    from . import task_speed

    suite = task_speed.load_suite(SUITE)
    suite["slices"] = [row for row in suite["slices"] if row["label"] in SLICES]
    used_sources = {row["source"] for row in suite["slices"]}
    suite["sources"] = {k: v for k, v in suite["sources"].items() if k in used_sources}
    references = {}
    for row in read_jsonl(args.gsm8k_reference):
        official = re.search(r"(?m)^####\s*(.+)$", row["answer"])
        if official is not None:
            references[row["question"]] = gsm8k_answer(official[0])
    historical_path = args.reference_manifest
    if historical_path is not None or (REPO / REFERENCE).is_file():
        historical = read_json(historical_path or REPO / REFERENCE)
    else:
        import subprocess

        historical = json.loads(
            subprocess.check_output(["git", "-C", str(REPO), "show", f"HEAD:{REFERENCE}"])
        )
    args.out.mkdir(parents=True, exist_ok=False)
    # This intermediate corpus and the final workload stay on Clariden.
    intermediate = args.out / "task-speed-intermediate.jsonl"
    manifest = task_speed.build_corpus(suite, args.source, intermediate)
    for label in SLICES:
        frozen = manifest["slices"][label]
        original = historical["slices"][label]
        for key in ("ids", "source_sha256"):
            if original[key] != frozen[key]:
                raise ValueError(f"{label} differs from the historical frozen {key}")
    prompts = [row for row in read_jsonl(intermediate) if row["workload"] in SLICES]
    answers = {}
    for row in prompts:
        row.pop("chat_template_kwargs", None)
        row["max_tokens"] = 4096 if row["workload"] in SAMPLED else 2048
        if row["workload"] == "math-gsm8k":
            reference = references.get(row["messages"][-1]["content"])
            if reference is None:
                raise ValueError(f"no GSM8K reference for frozen prompt {row['id']}")
            answers[row["id"]] = reference
    corpus = args.out / "corpus.jsonl"
    write_jsonl(corpus, prompts)
    gold = args.out / "gsm8k-references.json"
    write_json(gold, answers)
    manifest.update(
        {
            "corpus_sha256": file_sha256(corpus),
            "gsm8k_source_sha256": file_sha256(args.gsm8k_reference),
            "gsm8k_references_sha256": file_sha256(gold),
            "reference_manifest": REFERENCE,
            "reference_corpus_sha256": historical["corpus_sha256"],
            "screen_prompts": 8,
            "confirm_prompts": 24,
        }
    )
    for label in SLICES:
        manifest["slices"][label]["max_tokens"] = [4096 if label in SAMPLED else 2048]
    write_json(args.out / "corpus-manifest.json", manifest)
    intermediate.unlink()
    print(json.dumps({"corpus_sha256": manifest["corpus_sha256"], "slices": len(SLICES)}))


@dataclass(frozen=True)
class Cell:
    slice: str
    mode: str
    concurrency: int
    sampler: str
    seed: int
    max_tokens: int
    requests: int
    warmup_requests: int

    @property
    def id(self) -> str:
        return f"{self.slice}-{self.mode}-c{self.concurrency}-{self.sampler}-s{self.seed}"

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, **asdict(self)}


def make_cell(stage: str, slice_name: str, mode: str, load: int, seed: int = 1) -> Cell:
    count = COUNTS[stage]
    return Cell(
        slice_name,
        mode,
        load,
        "greedy" if seed == 1 else "sample",
        seed,
        128 if stage == "smoke" else (4096 if slice_name in SAMPLED else 2048),
        -(-max(count, 2 * load) // count) * count,
        load,
    )


def stage_cells(stage: str, block: int) -> list[Cell]:
    if stage == "smoke":
        return [
            make_cell(stage, label, mode, 1, seed)
            for label, seed in (("chat", 1), ("math-gsm8k", 11))
            for mode in MODES
        ]
    # Reverse mode order between blocks and alternate its first mode between shapes.
    specs = [(label, load, 1) for load in LOADS for label in SLICES]
    if stage == "confirm":
        specs += [(label, load, seed) for load in LOADS for label in SAMPLED for seed in SEEDS]
        specs += [(label, 128, 1) for label in HIGH_LOAD]
    return [
        make_cell(stage, label, mode, load, seed)
        for index, (label, load, seed) in enumerate(specs)
        for mode in MODES[:: (-1) ** (block - 1 + index)]
    ]


def selection_key(arm: str, mode: str, load: int) -> str:
    return f"{arm}/{mode}/c{load}"


def matrix(
    size: str,
    stage: str,
    block: int,
    selection: dict[str, Any] | None = None,
    partition: int = 1,
    partitions: int = 1,
) -> list[dict[str, Any]]:
    if not 1 <= block <= BLOCKS[stage]:
        raise ValueError(f"{stage} block must be in 1..{BLOCKS[stage]}")
    if not 1 <= partition <= partitions:
        raise ValueError("partition must be in 1..partitions")
    if stage == "matched" and size != "70b":
        raise ValueError("matched-data comparison requires the 70b target")
    if stage in {"confirm", "matched"} and (
        not selection or not selection.get("complete") or selection.get("size") != size
    ):
        raise ValueError("confirmation requires the complete frozen selection for this size")
    if stage == "matched":
        expected = {selection_key("think-off", mode, load) for mode in MODES for load in LOADS}
        if set(selection["selected"]) != expected or not all(
            k in K_VALUES for k in selection["selected"].values()
        ):
            raise ValueError("invalid depths in matched reference selection")
    cells = stage_cells(stage, block)
    if partitions > 1:
        # Keep both modes for a shape together. Assign shapes to identical
        # partitions across blocks despite reversal of mode order.
        if partitions > len(cells) // 2:
            raise ValueError("more partitions than prompt/load/sampler shapes")
        cells = [cell for i, cell in enumerate(cells) if i // 2 % partitions == partition - 1]
    heads = MATCHED_HEADS if stage == "matched" else HEADS[size]
    arms = [("plain", 0), *((arm, k) for arm in heads for k in K_VALUES)]
    if stage == "smoke":
        arms = [("plain", 0), *((arm, 3) for arm in HEADS[size])]
    if stage in {"screen", "matched"} and block == 2:
        arms.reverse()
    rotation = (partition - 1 + (block - 1 if stage == "confirm" else 0)) % len(arms)
    arms = arms[rotation:] + arms[:rotation]
    deployments = []
    for arm, k in arms:
        eligible = cells
        if selection is not None and stage in {"confirm", "matched"} and arm != "plain":
            reference = "think-off" if stage == "matched" else arm
            depths = selection["selected"]
            eligible = [
                cell
                for cell in cells
                if k
                == (
                    3
                    if cell.concurrency == 128
                    else depths[selection_key(reference, cell.mode, cell.concurrency)]
                )
            ]
        if eligible:
            deployments.append({"arm": arm, "k": k, "cells": [cell.to_dict() for cell in eligible]})
    return deployments


def metadata_args(fields: list[str]) -> dict[str, str]:
    metadata = {}
    for field in fields:
        key, equal, value = field.partition("=")
        if not equal or not key or not value or key in metadata:
            raise ValueError(f"expected unique metadata KEY=VALUE, received {field!r}")
        metadata[key] = value
    return metadata


def load_corpus(directory: Path) -> tuple[dict, dict, dict]:
    manifest = read_json(directory / "corpus-manifest.json")
    corpus = directory / "corpus.jsonl"
    gold = directory / "gsm8k-references.json"
    for path, key in ((corpus, "corpus_sha256"), (gold, "gsm8k_references_sha256")):
        if manifest[key] != file_sha256(path):
            raise ValueError(f"{path.name} differs from its frozen digest")
    prompts: dict[str, list] = defaultdict(list)
    for prompt in load_prompts(corpus):
        prompts[prompt.workload].append(prompt)
    for label in SLICES:
        if [prompt.id for prompt in prompts[label]] != manifest["slices"][label]["ids"]:
            raise ValueError(f"{label} differs from frozen prompt order")
    return manifest, prompts, read_json(gold)


def matrix_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--size", choices=HEADS, required=True)
    parser.add_argument("--stage", choices=BLOCKS, required=True)
    parser.add_argument("--block", type=int, required=True)
    parser.add_argument("--partition", type=int, default=1)
    parser.add_argument("--partitions", type=int, default=1)
    parser.add_argument("--selection", type=Path)


def load_matrix(args: argparse.Namespace) -> list[dict[str, Any]]:
    return matrix(
        args.size,
        args.stage,
        args.block,
        read_json(args.selection) if args.selection else None,
        args.partition,
        args.partitions,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("freeze")
    prep.add_argument("--source", type=Path, required=True)
    prep.add_argument("--gsm8k-reference", type=Path, required=True)
    prep.add_argument("--reference-manifest", type=Path)
    prep.add_argument("--out", type=Path, required=True)
    grid = sub.add_parser("matrix")
    matrix_args(grid)
    run = sub.add_parser("run")
    matrix_args(run)
    run.add_argument("--arm", choices=("plain", "think-on", *MATCHED_HEADS), required=True)
    run.add_argument("--k", type=int, choices=(0, *K_VALUES), required=True)
    run.add_argument("--corpus", type=Path, required=True)
    run.add_argument("--base-url", required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--metadata", action="append", default=[])
    run.add_argument("--request-timeout", type=float, default=1800)
    run.add_argument("--metrics-interval", type=float, default=1)
    for name in ("select", "report", "project"):
        operation = sub.add_parser(name)
        operation.add_argument("--root", type=Path, required=True)
        operation.add_argument("--out", type=Path, required=True)
        operation.add_argument("--size", choices=HEADS)
        operation.add_argument("--selection", type=Path, required=name != "select")
        if name == "project":
            operation.add_argument("--hour-budget", type=float, default=10.5)
            operation.add_argument("--launch-overhead-seconds", type=float, default=1200)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args)
    elif args.command == "matrix":
        print(json.dumps(load_matrix(args), indent=2))
    elif args.command == "run":
        from .dspark_paired_timing import run_deployment

        command = shlex.join([sys.executable, "-m", "apertus_bench.dspark_paired", *sys.argv[1:]])
        asyncio.run(run_deployment(args, command))
    else:
        from . import dspark_paired_report

        getattr(dspark_paired_report, args.command)(args)


if __name__ == "__main__":
    main()
