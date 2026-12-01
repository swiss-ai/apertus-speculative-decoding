#!/usr/bin/env python3
"""Audit the saved 70B DSpark Arrow data and match the source-linked 8B examples."""

import argparse
import concurrent.futures
import json
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as parquet
from dspark_template_audit import (
    ASSISTANT_START,
    END,
    EOS,
    START,
    WINDOW,
    describe_trace,
    inspect_window,
    sha256,
)

TARGET_REVISION = "aeba489e0809b4d72f8fc69701af66cd545f7ec3"
PROMPT_TOKENS = re.compile(rb'"prompt_tokens":\s*(\d+)')


def source_turns(path, row):
    file = parquet.ParquetFile(path)
    for i in range(file.num_row_groups):
        group_rows = file.metadata.row_group(i).num_rows
        if row < group_rows:
            conv = file.read_row_group(i, columns=["conversations"])["conversations"][row].as_py()
            users = [msg["value"] for msg in conv if msg["from"] in {"human", "user"}]
            answers = [msg["value"] for msg in conv if msg["from"] in {"assistant", "gpt"}]
            return users, answers
        row -= group_rows
    raise ValueError("source example row is outside the parquet file")


def locate_examples(corpus, prompts, examples, validation_rows):
    primary_ids = {
        row_id: kind for kind, record in examples.items()
        for row_id in (
            f"{record['primary_id']}_gen{i}".encode() for i in range(1 if kind == "single" else 2)
        )
    }
    row_pattern = re.compile(rb'"id":\s*"(' + b"|".join(map(re.escape, primary_ids)) + rb')"')
    matches = {}
    kept = []
    with corpus.open("rb") as f:
        for index, line in enumerate(f):
            prompt = PROMPT_TOKENS.search(line)
            if prompt is None:
                raise ValueError("missing prompt token count in regenerated row")
            if int(prompt[1]) < WINDOW:
                kept.append(index)
            row_id = row_pattern.search(line)
            if row_id:
                matches[index] = json.loads(line)
    kept = np.array(kept, dtype=np.int64)
    s1 = np.random.default_rng(0).permutation(index + 1)
    s1k = s1[np.isin(s1, kept)]
    order = s1k[np.random.default_rng(0).permutation(len(kept))]
    for index, val_position in validation_rows:
        if order[val_position] != index:
            raise ValueError("70B row order differs from the archived validation positions")
    found = {}
    for position, index in enumerate(order):
        if index not in matches:
            continue
        row = matches[index]
        row_id = row["id"]
        kind = primary_ids[row_id.encode()]
        record = examples[kind]
        users, answers = source_turns(
            prompts / record["source_parquet"], record["source_row_zero_based"]
        )
        split = "train" if position < int(0.9 * len(order)) else "validation"
        boundary = row["loss_mask"].index(1)
        trace = describe_trace(row, boundary, users, answers, split)
        trace = {key: value for key, value in trace.items() if not key.startswith("_")}
        found[position] = (kind, trace, row["input_ids"][:WINDOW], row["loss_mask"][:WINDOW])
    return len(order), found


def count_batch(batch, totals, selected, offset):
    input_ids, loss_mask = batch.column("input_ids"), batch.column("loss_mask")
    sequence_lengths = batch.column("seq_len").to_numpy()
    offsets = np.asarray(input_ids.offsets)
    if not np.array_equal(offsets, loss_mask.offsets):
        raise ValueError("misaligned token and mask lengths in the prepared dataset")
    if not np.array_equal(np.diff(offsets), sequence_lengths):
        raise ValueError("stored prepared row lengths disagree")
    start, end = int(offsets[0]), int(offsets[-1])
    offsets = offsets - start
    ids = input_ids.values.slice(start, end - start).to_numpy()
    mask = loss_mask.values.slice(start, end - start).to_numpy()
    supervised_lengths = np.add.reduceat(mask, offsets[:-1])
    boundaries = offsets[1:] - supervised_lengths
    if (supervised_lengths <= 0).any() or (boundaries <= offsets[:-1]).any():
        raise ValueError("missing prompt or supervision in the prepared dataset")
    if (sequence_lengths > WINDOW).any():
        raise ValueError("prepared row exceeds training window")
    if (mask < 0).any() or (mask > 1).any():
        raise ValueError("mask entries must be 0 or 1")
    mask_changes = np.flatnonzero(np.diff(mask) != 0) + 1
    within_rows = mask_changes[~np.isin(mask_changes, offsets)]
    if not np.array_equal(within_rows, boundaries):
        raise ValueError("prepared row has a non-contiguous training boundary")
    if (mask[offsets[:-1]] != 0).any() or (mask[offsets[1:] - 1] != 1).any():
        raise ValueError("prepared row has a reversed training boundary")
    totals["rows"] += batch.num_rows
    totals["supervised_tokens"] += int(supervised_lengths.sum())
    totals["has_bos"] += int(np.count_nonzero(ids[offsets[:-1]] == 1))
    totals["prompt_ends_with_assistant_start"] += int(
        np.count_nonzero(ids[boundaries - 1] == ASSISTANT_START)
    )
    for eos in sorted(EOS):
        totals[f"terminal_token_{eos}"] += int(np.count_nonzero(ids[offsets[1:] - 1] == eos))
    marker_positions = np.flatnonzero((ids == START) | (ids == END))
    reasoning_rows = np.unique(np.searchsorted(offsets, marker_positions, side="right") - 1)
    for row_index in reasoning_rows:
        first, last = int(offsets[row_index]), int(offsets[row_index + 1])
        details = Counter()
        inspect_window(
            details, ids[first:last].tolist(), mask[first:last].tolist(),
            int(boundaries[row_index]) - first,
        )
        totals.update({key: count for key, count in details.items() if not (
            key in {"supervised_tokens", "mask_tokens", "supervised_terminal_eos"}
            or key.startswith("terminal_token_")
        )})
    for position, (_, trace, expected_ids, expected_mask) in selected.items():
        if offset <= position < offset + batch.num_rows:
            first, last = offsets[position - offset:position - offset + 2]
            trace["prepared_ids_and_mask_match_arrow"] = (
                ids[first:last].tolist() == expected_ids
                and mask[first:last].tolist() == expected_mask
            )
            if not trace["prepared_ids_and_mask_match_arrow"]:
                raise ValueError("source-linked trace does not match the prepared Arrow row")


def count_shard(args):
    path, row_start, split_at, selected = args
    counts = {"train": Counter(), "validation": Counter()}
    offset = row_start
    with pa.memory_map(str(path), "r") as stream:
        for batch in pa.ipc.open_stream(stream):
            train_size = max(0, min(batch.num_rows, split_at - offset))
            if train_size:
                count_batch(batch.slice(0, train_size), counts["train"], selected, offset)
            if train_size < batch.num_rows:
                count_batch(
                    batch.slice(train_size),
                    counts["validation"],
                    selected,
                    offset + train_size,
                )
            offset += batch.num_rows
    return counts, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--traces-8b", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trace-out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    if (args.target / ".revision").read_text().strip() != TARGET_REVISION:
        raise ValueError("wrong 70B target revision")
    if args.out.exists() or args.trace_out.exists():
        raise FileExistsError("choose fresh audit output paths")
    validation_path = args.corpus.parent / "val_rows.tsv"
    with validation_path.open() as f:
        header = next(f).strip().split()
        if header != ["prepared_row", "jsonl_line", "id"]:
            raise ValueError("unexpected archived validation schema")
        validation = [(int(line), int(position)) for position, line, _ in map(str.split, f)]
    examples = json.loads(args.traces_8b.read_text())
    rows, selected = locate_examples(args.corpus, args.source, examples, validation)
    print(f"regeneration row order verified on {len(validation)} archived validation positions",
          flush=True)
    state = args.prepared / "state.json"
    info = args.prepared / "dataset_info.json"
    files = [
        args.prepared / f["filename"] for f in json.loads(state.read_text())["_data_files"]
    ]
    if len(selected) != 3:
        print(f"found {len(selected)}/3 requested source-linked generations", flush=True)
    # The prepared dataset's state names Arrow shards in training order.
    split_at = int(rows * 0.9)
    row_starts = []
    offset = 0
    for path in files:
        row_starts.append(offset)
        with pa.memory_map(str(path), "r") as stream:
            offset += sum(batch.num_rows for batch in pa.ipc.open_stream(stream))
    if offset != rows:
        raise ValueError("prepared Arrow row count differs from reconstructed row count")
    totals = {"train": Counter(), "validation": Counter()}
    matched = {}
    tasks = [
        (path, start, split_at, {p: t for p, t in selected.items() if start <= p < stop})
        for path, start, stop in zip(files, row_starts, row_starts[1:] + [rows], strict=True)
    ]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for counts, traces in pool.map(count_shard, tasks):
            for split, count in counts.items():
                totals[split].update(count)
            matched.update(traces)
    if totals["train"]["rows"] != split_at or totals["validation"]["rows"] != len(validation):
        raise ValueError("prepared split differs from archived split")
    receipt = {
        "target_revision": TARGET_REVISION,
        "template_sha256": sha256(args.target / "chat_template.jinja"),
        "tokenizer_sha256": sha256(args.target / "tokenizer.json"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "training_window": WINDOW,
        "actual_arrow_shards": len(files),
        "arrow_state_sha256": sha256(state),
        "arrow_dataset_info_sha256": sha256(info),
        "regenerated_sha256": sha256(args.corpus),
        "validation_rows_sha256": sha256(validation_path),
        "prepared": totals,
    }
    with args.out.open("x") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
        f.write("\n")
    with args.trace_out.open("x") as f:
        json.dump(
            {position: {"kind": kind, "trace": trace}
             for position, (kind, trace, _, _) in matched.items()},
            f, indent=2, sort_keys=True,
        )
        f.write("\n")


if __name__ == "__main__":
    main()
