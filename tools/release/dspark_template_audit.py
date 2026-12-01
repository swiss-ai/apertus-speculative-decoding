#!/usr/bin/env python3
"""Audit frozen Apertus 8B DSpark corpora on Clariden and export only counts."""

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

VERSION = "a411d838600baf0e3635a3daf66fb7c55fc97bb6"
SOURCE_SHA256 = (
    "06d223e493c9e3822c7862ae0705c1a0e4705fd21385276917fc8348e7ce7b0f",
    "b596ee25d864caee19f34f9dd26dbddbff08b8b8b7621b12307aca4999eb92ab",
    "4f19b5301415821c3668f51c2c9efd4d8273f3bc996a17ebb4ab9a774b366ded",
    "bcb8dba3d5404f2a1e3efda56d32455ccb8341ac1c62c71b46910570b2a304cc",
    "0bf70a9f4d429bedc055d14055eef7d3c1d015e10f819036089daf9503422d55",
    "932bde36acc6887b7c176bad9ffa5b83d1850b2e8735e302613b85976ac9a12d",
)
WINDOW = 8192
START, END = 32, 33
EOS = {2, 68, 72}
ASSISTANT_START, ASSISTANT_END = 67, 68
CONTROL_IDS = {1, 2, 32, 33, 61, 62, 63, 64, 65, 66, 67, 68, 71, 72, 73, 74}
REASONING_TAGS = {
    "think": ("<think>", "</think>"),
    "apertus": ("<|inner_prefix|>", "<|inner_suffix|>"),
    "analysis": ("<analysis>", "</analysis>"),
    "reasoning": ("<reasoning>", "</reasoning>"),
    "square_think": ("[THINK]", "[/THINK]"),
}
REASONING_HEADING = re.compile(
    r"(?im)^\s*#{0,6}\s*(?:\*\*)?(?:reasoning|chain of thought|thought process)"
    r"(?:(?:\*\*)?\s*:|\*\*\s*$)"
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_tags(content):
    """Find explicitly delimited blocks without guessing from prose."""
    content = content.casefold()
    paired = set()
    seen = set()
    for name, (start, end) in REASONING_TAGS.items():
        start, end = start.casefold(), end.casefold()
        left = content.find(start)
        right = content.find(end, left + len(start)) if left >= 0 else -1
        if left >= 0 or end in content:
            seen.add(name)
        if right >= 0 and content[left + len(start):right].strip():
            paired.add(name)
    return seen, paired


def read_source(source):
    import pyarrow.parquet as parquet

    per_source = defaultdict(Counter)
    files = sorted(source.glob("*.parquet"))
    if len(files) != 6:
        raise ValueError("expected all six pinned OPB parquet shards")
    kept = 0
    candidates = {}
    candidate_counts = Counter()
    receipts = []
    for file, expected in zip(files, SOURCE_SHA256, strict=True):
        digest = sha256(file)
        if digest != expected:
            raise ValueError(f"unexpected OPB parquet digest for {file.name}")
        receipts.append({"file": file.name, "sha256": digest, "bytes": file.stat().st_size})
        arrow = parquet.ParquetFile(file)
        original_row = 0
        for batch in arrow.iter_batches(batch_size=1024, columns=["conversations", "source"]):
            values = batch.to_pydict()
            for conversation, label in zip(values["conversations"], values["source"], strict=True):
                count = per_source[label]
                count["rows"] += 1
                eligible = (
                    len(conversation) >= 2
                    and conversation[0]["from"] in {"human", "user"}
                    and bool(conversation[0]["value"])
                )
                count["eligible_rows"] += eligible
                if eligible:
                    kept += 1
                assistants = [
                    msg.get("value") or "" for msg in conversation
                    if msg.get("from") in {"assistant", "gpt"}
                ]
                count["assistant_turns"] += len(assistants)
                count["eligible_assistant_turns"] += len(assistants) if eligible else 0
                paired_turns = 0
                for content in assistants:
                    seen, paired = source_tags(content)
                    paired_turns += bool(paired)
                    count["assistant_turns_with_any_tag"] += bool(seen)
                    count["assistant_turns_with_paired_nonempty_block"] += bool(paired)
                    count["assistant_turns_with_reasoning_heading"] += bool(
                        REASONING_HEADING.search(content)
                    )
                    for tag in paired:
                        count[f"paired_{tag}_turns"] += 1
                count["rows_with_paired_nonempty_block"] += bool(paired_turns)
                count["eligible_rows_with_paired_nonempty_block"] += (
                    eligible and bool(paired_turns)
                )
                count["eligible_assistant_turns_with_paired_nonempty_block"] += (
                    paired_turns if eligible else 0
                )
                if eligible:
                    users = [
                        msg["value"] for msg in conversation if msg["from"] in {"human", "user"}
                    ]
                    kind = "single" if len(users) == len(assistants) == 1 else "multi"
                    key = (kind, bool(paired_turns))
                    if len(users) == len(assistants) and candidate_counts[key] < 250:
                        candidates[kept - 1] = (kind, users, assistants, file.name, original_row)
                        candidate_counts[key] += 1
                original_row += 1
    order = list(range(kept))
    random.Random(0).shuffle(order)
    selected = {
        f"opb-{i:07d}": candidates[original]
        for i, original in enumerate(order)
        if original in candidates
    }
    return {"shards": receipts, "sources": dict(per_source)}, selected


def inspect_window(count, ids, mask, boundary):
    """Count Apertus inner spans and stop tokens within one supervising window."""
    completion = ids[boundary:]
    if not completion:
        return
    prompt = ids[:boundary]
    count["supervised_tokens"] += len(completion)
    count["supervised_terminal_eos"] += completion[-1] in EOS
    if completion[-1] in EOS:
        count[f"terminal_token_{completion[-1]}"] += 1
    count["prompt_history_contains_inner_marker"] += START in prompt[:-1] or END in prompt
    count["reasoning_seeded_in_prompt"] += prompt[-1] == START
    start = -1 if prompt[-1] == START else None
    complete_spans = 0
    closed_reasoning_tokens = 0
    open_reasoning_tokens = 0
    if start is not None or START in completion or END in completion:
        for i, token in enumerate(completion):
            if token == START:
                start = i
            elif token == END and start is not None:
                closed_reasoning_tokens += i - start - 1
                complete_spans += 1
                start = None
        if start is not None:
            open_reasoning_tokens = len(completion) - start - 1
        count["rows_with_inner_start_or_end"] += 1
    count["rows_with_complete_nonempty_reasoning"] += bool(
        complete_spans and closed_reasoning_tokens
    )
    count["rows_with_unclosed_reasoning"] += start is not None
    reasoning_tokens = closed_reasoning_tokens + open_reasoning_tokens
    count["rows_with_any_reasoning_tokens"] += bool(reasoning_tokens)
    count["reasoning_tokens_excluding_delimiters"] += reasoning_tokens
    count["supervised_inner_start"] += completion.count(START)
    count["supervised_inner_end"] += completion.count(END)
    count["mask_tokens"] += mask.count(1)


def normalize(value):
    return " ".join((value or "").split())


def token_digest(tokens):
    return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()


def describe_trace(row, boundary, users, original_assistants, split):
    ids, mask, rendered = (row[key] for key in ("input_ids", "loss_mask", "text"))
    generation = int(row["id"].rsplit("_gen", 1)[-1])
    prompt_text, _, _ = rendered.rpartition("<|assistant_start|>")
    prompt_users = re.findall(r"<\|user_start\|>(.*?)<\|user_end\|>", prompt_text, flags=re.S)
    earlier_replies = re.findall(
        r"<\|assistant_start\|>(.*?)<\|assistant_end\|>", prompt_text, flags=re.S,
    )
    raw, prepared = Counter(), Counter()
    inspect_window(raw, ids, mask, boundary)
    inspect_window(prepared, ids[:WINDOW], mask[:WINDOW], min(WINDOW, boundary))
    prior = []
    # This trace follows the first prior assistant reply in a conversation.
    if ASSISTANT_START in ids[:boundary - 1]:
        start = ids.index(ASSISTANT_START) + 1
        try:
            stop = ids.index(ASSISTANT_END, start, boundary) + 1
        except ValueError:
            stop = start
        prior = ids[start:stop]
    return {
        "generation": generation,
        "split": split,
        "source_user_turns": len(users),
        "source_assistant_turns": len(original_assistants),
        "source_assistant_turns_with_explicit_blocks": sum(
            bool(source_tags(answer)[1]) for answer in original_assistants
        ),
        "source_user_prefix_matches_rendered": [normalize(text) for text in prompt_users]
        == [normalize(text) for text in users[: generation + 1]],
        "source_assistant_verbatim_in_history": any(
            normalize(text) == normalize(original)
            for text in earlier_replies
            for original in original_assistants
        ),
        "deliberation": (
            "enabled" if "Deliberation: enabled" in rendered else
            "disabled" if "Deliberation: disabled" in rendered else "unrecognized"
        ),
        "finish_reason": row["metadata"]["finish_reason"],
        "raw_tokens": len(ids),
        "masked_prompt_tokens": boundary,
        "raw_reasoning_tokens": raw["reasoning_tokens_excluding_delimiters"],
        "prepared_tokens": min(len(ids), WINDOW),
        "prepared_supervised_tokens": prepared["supervised_tokens"],
        "prepared_reasoning_tokens": prepared["reasoning_tokens_excluding_delimiters"],
        "prepared_last_token_is_eos": bool(prepared["supervised_terminal_eos"]),
        "prior_reply_contains_inner_block": START in prior and END in prior,
        "controls": [
            [i, token, keep]
            for i, (token, keep) in enumerate(zip(ids[:WINDOW], mask[:WINDOW], strict=True))
            if token in CONTROL_IDS
        ],
        # Private intermediates for comparing generated tokens with the next prompt.
        "_completion_sha256": token_digest(ids[boundary:]),
        "_prior_reply_sha256": token_digest(prior) if prior else None,
    }


def scan_range(argument):
    file, start, end, thinking, heldout, selected = argument
    raw = Counter()
    prepared = defaultdict(Counter)
    traces = defaultdict(list)
    byte_digest = hashlib.sha256()
    deliberation = "Deliberation: enabled" if thinking else "Deliberation: disabled"
    with file.open("rb") as stream:
        if start:
            stream.seek(start - 1)
            if stream.read(1) != b"\n":
                stream.readline()
        offset = stream.tell()
        while offset < end:
            line = stream.readline()
            if not line:
                break
            offset += len(line)
            byte_digest.update(line)
            row = json.loads(line)
            ids, mask = row["input_ids"], row["loss_mask"]
            if len(ids) != len(mask) or not ids or not mask[0] == 0 or not mask[-1] == 1:
                raise ValueError("invalid saved training row")
            boundary = mask.index(1)
            if mask.count(0) != boundary or mask.count(1) != len(mask) - boundary:
                raise ValueError("non-contiguous generation boundary")
            meta = row["metadata"]
            if meta["sampling_params"]["chat_template_kwargs"]["enable_thinking"] is not thinking:
                raise ValueError("recorded thinking mode differs from the corpus label")
            raw["rows"] += 1
            raw["prompt_token_count_differs_from_mask"] += (
                meta["usage"]["prompt_tokens"] != boundary
            )
            raw[f"finish_{meta['finish_reason']}"] += 1
            raw["rows_longer_than_window"] += len(ids) > WINDOW
            raw["has_bos"] += ids[0] == 1
            raw["prompt_ends_with_assistant_start"] += ids[boundary - 1] == ASSISTANT_START
            raw["missing_expected_deliberation_label"] += deliberation not in row["text"]
            inspect_window(raw, ids, mask, boundary)
            split = "validation" if row["id"] in heldout else "train"
            if boundary >= WINDOW:
                raw["dropped_no_supervised_tokens"] += 1
                split = "dropped"
            else:
                counts = prepared[split]
                counts["rows"] += 1
                counts["clipped_rows"] += len(ids) > WINDOW
                inspect_window(counts, ids[:WINDOW], mask[:WINDOW], boundary)
            primary = row["primary_id"]
            if primary in selected:
                _, users, assistants, _, _ = selected[primary]
                traces[primary].append(describe_trace(row, boundary, users, assistants, split))
    receipt = {"start_byte": start, "end_byte": end, "sha256": byte_digest.hexdigest()}
    return raw, prepared, traces, receipt


def summarize_mode(executor, root, mode, workers, selected):
    name = f"open-perfectblend_apertus15-8b_thinking-{mode}_seed0.jsonl"
    mode_root = root / f"dspark-opb-thinking-{mode}"
    file = mode_root / name
    heldout_path = mode_root / "val_ids.txt"
    heldout = set(heldout_path.read_text().splitlines())
    size = file.stat().st_size
    ranges = [(size * i // workers, size * (i + 1) // workers) for i in range(workers)]
    args = [(file, start, end, mode == "on", heldout, selected) for start, end in ranges]
    raw, prepared, traces, receipts = Counter(), defaultdict(Counter), defaultdict(list), []
    for raw_part, prepared_part, traces_part, receipt in executor.map(scan_range, args):
        raw.update(raw_part)
        for split, part in prepared_part.items():
            prepared[split].update(part)
        for primary, part in traces_part.items():
            traces[primary].extend(part)
        receipts.append(receipt)
    if prepared["validation"]["rows"] != len(heldout):
        raise ValueError("prepared validation row count disagrees with archived val_ids.txt")
    return {
        "input": {
            "file": name, "bytes": size, "sha256": sha256(file),
            "scanned_ranges": receipts,
            "validation_ids_sha256": sha256(heldout_path),
        },
        "raw": raw, "prepared": prepared,
    }, traces


def trace_handoff(selected, modes):
    """Choose one source-linked single and multi-turn conversation deterministically."""
    result = {}
    for kind in ("single", "multi"):
        for primary, (candidate_kind, _, _, shard, row_index) in sorted(selected.items()):
            if candidate_kind != kind:
                continue
            records = {mode: sorted(traces.get(primary, []), key=lambda x: x["generation"])
                       for mode, traces in modes.items()}
            if any(len(rows) < (1 if kind == "single" else 2) for rows in records.values()):
                continue
            if any(not row["source_user_prefix_matches_rendered"] for rows in records.values()
                   for row in rows):
                continue
            if not records["on"][0]["prepared_reasoning_tokens"]:
                continue
            # Keep the first two turns for the multi-turn example.
            for mode, rows in records.items():
                if kind == "multi":
                    rows[1]["previous_regenerated_completion_matches_history"] = (
                        rows[1]["_prior_reply_sha256"] == rows[0]["_completion_sha256"]
                    )
                records[mode] = [
                    {key: value for key, value in row.items() if not key.startswith("_")}
                    for row in rows[: (1 if kind == "single" else 2)]
                ]
            # Keep the original source mapping within the cluster job directory.
            result[kind] = {
                "source_parquet": shard, "source_row_zero_based": row_index,
                "primary_id": primary, "modes": records,
            }
            break
    if result.keys() != {"single", "multi"}:
        raise ValueError("could not match both requested trace shapes")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trace-out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if (args.target / ".revision").read_text().strip() != VERSION:
        raise ValueError("target revision differs from the frozen Apertus 8B release")
    if args.out.exists():
        raise FileExistsError(args.out)
    source, selected = read_source(args.source)
    print(f"original OPB scanned, {len(selected)} trace candidates", flush=True)
    data, traces = {}, {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for mode in ("off", "on"):
            data[mode], traces[mode] = summarize_mode(
                pool, args.corpus_root, mode, args.workers, selected
            )
            print(f"{mode} corpus scanned", flush=True)
    result = {
        "target_revision": VERSION,
        "target_template_sha256": sha256(args.target / "chat_template.jinja"),
        "target_tokenizer_sha256": sha256(args.target / "tokenizer.json"),
        "training_window": WINDOW,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "source": source,
        "modes": data,
    }
    with args.out.open("x") as output:
        json.dump(result, output, indent=2, sort_keys=True)
        output.write("\n")
    with args.trace_out.open("x") as output:
        json.dump(trace_handoff(selected, traces), output, indent=2, sort_keys=True)
        output.write("\n")


if __name__ == "__main__":
    main()
