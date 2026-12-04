"""Materialize a one-epoch 70B comparison without cropping native responses."""

import argparse
import array
import collections
import hashlib
import itertools
import json
import os
import sqlite3
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from budget import choose_off, paired_packs
from corpus_coverage import build as validate_corpus
from index_off import row_key, stable
from regenerate import MODEL_REVISION, digest

EOS = {2, 68, 72}
INNER_PREFIX, INNER_SUFFIX = 32, 33


@dataclass(slots=True)
class Row:
    key: str
    n: int
    p: int
    pos: int
    mode: str
    opened: bool
    closed: bool


class Pool:
    def __init__(self, cache, heldout):
        self.cache, self.heldout = cache, heldout
        self.train = {"on": {}, "off": {}}
        self.validation = []
        self.counts = collections.Counter()
        self.lengths = collections.Counter()

    def add(self, mode, r, prompt, complete, clean):
        self.counts[mode, "generated"] += 1
        ids, key = r["input_ids"], r["id"]
        conv, turn = row_key(key)
        n = len(ids)
        if not 0 < prompt < n:
            raise ValueError(f"bad token boundary on {key}")
        if not clean or not complete or ids[-1] not in EOS or n > 8192:
            self.counts[mode, "unclean_ancestry"] += not clean
            self.counts[mode, "incomplete_answer"] += not complete
            self.counts[mode, "no_terminal_eos"] += ids[-1] not in EOS
            self.counts[mode, "exceeds_training_context"] += n > 8192
            return
        self.counts[mode, "eligible"] += 1
        self.lengths[mode, n // 512] += 1
        if conv in self.heldout and mode != (
            "off" if stable("validation-mode", conv) % 2 else "on"
        ):
            return
        pos = self.cache.tell()
        array.array("I", ids).tofile(self.cache)
        item = Row(
            key, n, prompt, pos, mode, INNER_PREFIX in ids[prompt:], INNER_SUFFIX in ids[prompt:]
        )
        if conv in self.heldout:
            self.validation.append(item)
        else:
            if (conv, turn) in self.train[mode]:
                raise ValueError(f"duplicate {mode} {key}")
            self.train[mode][conv, turn] = item


def collect_on(campaign, pool):
    for part in range(256):
        folder = campaign / "parts" / f"part-{part:03d}"
        for path in sorted(folder.glob("attempt-*.jsonl")):
            with path.open("rb") as stream:
                for line in stream:
                    if line.endswith(b"\n"):
                        for r in json.loads(line)["rows"]:
                            if r["status"] == "generated":
                                pool.add(
                                    "on",
                                    r,
                                    r["prompt_tokens"],
                                    r["answer_complete"],
                                    not r["ancestor_incomplete"],
                                )
                            else:
                                pool.counts["on", r["status"]] += 1


def make_pairs(pool):
    on, off = pool.train["on"], pool.train["off"]
    deltas = []
    for conv, seq in itertools.groupby(sorted(on), key=lambda k: k[0]):
        keys = list(seq)
        if not all(k in off for k in keys):
            continue
        dp = sum(off[k].p - on[k].p for k in keys)
        dn = sum(off[k].n - on[k].n for k in keys)
        deltas.append((conv, dn - dp, dp, len(keys)))
    supervised = sum(r.n - r.p for r in on.values())
    selected, optimization = choose_off(deltas, len(on), supervised, sum(r.n for r in on.values()))
    eligible_convs = {c for c, *_ in deltas}
    by_delta = collections.defaultdict(collections.Counter)
    for key, a in on.items():
        if key[0] in eligible_convs:
            b = off[key]
            difference = (b.n - b.p) - (a.n - a.p)
            bucket = 256 * (difference // 256)
            by_delta[bucket]["eligible_examples"] += 1
            by_delta[bucket]["selected_off_examples"] += key[0] in selected
    realized_off = [r for key, r in off.items() if key in on and key[0] in selected]
    optimization.update(
        requested_off_example_fraction=0.5,
        requested_off_supervision_fraction=None,
        achieved_off_example_fraction=len(realized_off) / len(on),
        achieved_off_supervision_fraction=sum(r.n - r.p for r in realized_off) / supervised,
        selection_by_off_minus_on_completion_tokens_256wide=dict(sorted(by_delta.items())),
    )
    pairs = [(a, off[k] if k[0] in selected else a) for k, a in on.items()]
    pairs.sort(key=lambda pair: stable("training-order", pair[0].key))
    val = sorted(pool.validation, key=lambda r: stable("validation-order", r.key))
    if not val:
        raise ValueError("no usable validation population")
    return pairs, val, optimization


def arrow_dataset(out, cache_path, items):
    import datasets
    from datasets.arrow_writer import ArrowWriter

    schema = datasets.Features(
        {
            "input_ids": datasets.Sequence(datasets.Value("int32")),
            "loss_mask": datasets.Sequence(datasets.Value("int8")),
            "seq_len": datasets.Value("int32"),
        }
    )
    staging = cache_path.parent / (out.name + ".arrow")
    with ArrowWriter(path=str(staging), features=schema, writer_batch_size=256) as writer:
        with cache_path.open("rb") as cache:
            for r in items:
                cache.seek(r.pos)
                ids = array.array("I")
                ids.fromfile(cache, r.n)
                writer.write(
                    {
                        "input_ids": ids.tolist(),
                        "loss_mask": [0] * r.p + [1] * (r.n - r.p),
                        "seq_len": r.n,
                    }
                )
        writer.finalize()
    ds = datasets.Dataset.from_file(str(staging))
    ds.save_to_disk(str(out), max_shard_size="512MB")
    if len(datasets.load_from_disk(str(out))) != len(ds):
        raise ValueError(f"incomplete output at {out}")
    staging.unlink()


def save_packs(folder, cache, items, packs, replicas):
    import numpy as np

    tokens = np.memmap(cache, mode="r", dtype="<i4")
    counts, checksums, offsets, indices = [], [], [0], []
    for members in packs:
        h = hashlib.sha256()
        metrics = np.zeros(8, dtype=np.int64)
        for i in members:
            r = items[i]
            mode = int(r.mode == "off")
            metrics[mode] += 1
            metrics[2 + mode] += r.n - r.p
            metrics[4:] += (r.n, r.opened, r.closed, 1)
            offset = r.pos // 4
            h.update(tokens[offset : offset + r.n].tobytes())
            h.update(bytes(r.p) + b"\x01" * (r.n - r.p))
        if metrics[4] > 8192 or metrics[7] == 0:
            raise ValueError("invalid distributed pack")
        counts.append(metrics)
        checksums.append(h.hexdigest())
        indices.extend(members)
        offsets.append(len(indices))
    if sorted(indices) != list(range(len(items))):
        raise ValueError("packed dataset is not an exact epoch")
    lengths = np.asarray([r.n for r in items], dtype="<i4")
    np.savez(
        folder / "training-packs.npz",
        indices=np.asarray(indices, dtype="<i4"),
        dataset_modes=np.asarray([r.mode == "off" for r in items], dtype="u1"),
        offsets=np.asarray(offsets, dtype="<i4"),
        hashes=np.asarray(checksums, dtype="S64"),
        counts=np.asarray(counts),
        replicas=replicas,
        length_sha256=hashlib.sha256(lengths).hexdigest(),
    )
    aggregate = np.sum(counts, axis=0).tolist()
    names = (
        "on_examples",
        "off_examples",
        "on_tokens",
        "off_tokens",
        "input_tokens",
        "inner_prefix_examples",
        "inner_suffix_examples",
        "terminal_eos_examples",
    )
    return dict(zip(names, aggregate, strict=True))


def write_run(args, build, temp, ref, db, heldout):
    cache_path = Path(temp) / "tokens.uint32"
    bad = dict(db.execute("SELECT conv,MIN(turn) FROM rows WHERE natural=0 GROUP BY conv"))
    with cache_path.open("wb") as cache:
        pool = Pool(cache, heldout)
        off_sha = hashlib.sha256()
        with open(ref["source"], "rb") as stream:
            for line in stream:
                off_sha.update(line)
                r = json.loads(line)
                conv, turn = row_key(r["id"])
                pool.add(
                    "off",
                    r,
                    r["metadata"]["usage"]["prompt_tokens"],
                    r["metadata"]["finish_reason"] == "stop",
                    turn <= bad.get(conv, turn),
                )
        if off_sha.hexdigest() != ref["source_sha256"]:
            raise ValueError("historical 70B corpus changed after audit")
        collect_on(args.campaign, pool)
    pairs, val, optimization = make_pairs(pool)
    all_items = [[x[col] for x in pairs] for col in (0, 1)]
    steps, schedules = paired_packs(
        [r.n for r in all_items[0]], [r.n for r in all_items[1]], args.replicas
    )
    with (build / "heldout-conversations.txt").open("w") as f:
        f.writelines(f"opb-{k:07d}\n" for k in sorted(heldout))
    with (build / "allocation.tsv").open("w") as f:
        f.write(
            "split\ton_mode\ton_id\tmix_mode\tmix_id\ton_input\ton_prompt\tmix_input\tmix_prompt\n"
        )
        for split_name, rows in (("train", pairs), ("validation", ((r, r) for r in val))):
            for a, b in rows:
                if a.key != b.key:
                    raise ValueError("different source turn in the matched arms")
                f.write(
                    f"{split_name}\t{a.mode}\t{a.key}\t{b.mode}\t{b.key}\t{a.n}\t{a.p}\t{b.n}\t{b.p}\n"
                )
    fraction = (len(pairs) + 0.5) / (len(pairs) + len(val))
    if int(fraction * (len(pairs) + len(val))) != len(pairs):
        raise ValueError("incorrect trainer split boundary")
    report = {
        "model_revision": MODEL_REVISION,
        "optimizer_seed": 42,
        "sampler_seed": 0,
        "train_data_ratio": fraction,
        "expected_optimizer_steps": steps,
        "replicas": args.replicas,
        "train_rows": len(pairs),
        "validation_rows": len(val),
        "job": os.getenv("SLURM_JOB_ID"),
        "eligible_counts": {"/".join(k): v for k, v in pool.counts.items()},
        "eligible_length_histogram": {f"{m}/{b}": n for (m, b), n in pool.lengths.items()},
        "heldout_split_sha256": digest(build / "heldout-conversations.txt"),
        "allocation_sha256": digest(build / "allocation.tsv"),
        "optimization": optimization,
        "extra_training_truncation": 0,
        "off_corpus_sha256": ref["source_sha256"],
        "on_corpus_coverage_sha256": digest(args.campaign / "coverage.json"),
        "arms": {},
    }
    for arm, items, packs in zip(("on-only", "mixed"), all_items, schedules, strict=True):
        folder = build / arm
        arrow_dataset(folder, cache_path, itertools.chain(items, val))
        summary = save_packs(folder, cache_path, items, packs, args.replicas)
        files = {p.name: digest(p) for p in sorted(folder.iterdir()) if p.is_file()}
        (folder / "dataset-manifest.json").write_text(
            json.dumps(files, indent=2, sort_keys=True) + "\n"
        )
        summary["dataset_manifest_sha256"] = digest(folder / "dataset-manifest.json")
        summary["packed_padded_tokens"] = steps * args.replicas * 8192
        summary["length_histogram"] = dict(
            sorted(collections.Counter(r.n // 512 for r in items).items())
        )
        report["arms"][arm] = summary
    a, b = report["arms"].values()
    if (
        a["on_tokens"] != b["on_tokens"] + b["off_tokens"]
        or a["on_examples"] != b["on_examples"] + b["off_examples"]
    ):
        raise ValueError("unbalanced packed training corpus")
    (build / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")


def run(args):
    if sys.byteorder != "little" or array.array("I").itemsize != 4:
        raise RuntimeError("cache requires little-endian uint32")
    if args.out.exists():
        raise FileExistsError(args.out)
    census = validate_corpus(args.campaign)
    ledger = args.campaign / "coverage.json"
    proof = json.dumps(census, indent=2, sort_keys=True) + "\n"
    if ledger.exists() and ledger.read_text() != proof:
        raise ValueError("sealed output disagrees with the recorded full-coverage ledger")
    if not ledger.exists():
        tmp = ledger.with_suffix(".json.prepare-tmp")
        tmp.write_text(proof)
        tmp.replace(ledger)
    db = sqlite3.connect(f"file:{args.campaign}/source/off.sqlite?mode=ro", uri=True)
    ref = json.loads(db.execute("SELECT report FROM provenance").fetchone()[0])
    val_path = Path(ref["val_ids"])
    if digest(val_path) != ref["val_ids_sha256"]:
        raise ValueError("historical validation IDs changed")
    heldout = {row_key(s)[0] for s in val_path.read_text().splitlines()}
    args.cache.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(dir=args.cache) as temp,
        tempfile.TemporaryDirectory(dir=args.out.parent) as stage,
    ):
        build = Path(stage) / "matched"
        build.mkdir()
        write_run(args, build, temp, ref, db, heldout)
        build.rename(args.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--campaign", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--replicas", type=int, default=32)
    run(ap.parse_args())
