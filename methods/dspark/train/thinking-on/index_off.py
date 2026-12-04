"""Index the existing restricted 70B thinking-off corpus without copying its tokens."""

import argparse
import collections
import hashlib
import json
import os
import re
import sqlite3
import tempfile
from pathlib import Path


def row_key(text):
    hit = re.fullmatch(r"opb-(\d{7})_gen(\d+)", text)
    if not hit:
        raise ValueError(f"unexpected OPB row id {text}")
    return tuple(map(int, hit.groups()))


def stable(seed, key):
    return int.from_bytes(hashlib.blake2b(f"{seed}:{key}".encode(), digest_size=8).digest(), "big") >> 1


def split(primary, heldout):
    return int(primary in heldout), stable("mode-cohort", primary) % 2


def build(path, val_ids, output):
    val = val_ids.read_bytes()
    heldout = {row_key(line.decode())[0] for line in val.splitlines()}
    digest = hashlib.sha256()
    counts = collections.Counter()
    db = sqlite3.connect(output)
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("CREATE TABLE rows (conv INT, turn INT, n INT, p INT, natural INT, eos INT, "
               "val INT, cohort INT, tie INT, pos INT, size INT, PRIMARY KEY(conv, turn)) WITHOUT ROWID")
    with path.open("rb") as stream:
        batch = []
        pos = 0
        for line in stream:
            digest.update(line)
            r = json.loads(line)
            conv, turn = row_key(r["id"])
            if r["primary_id"] != f"opb-{conv:07d}":
                raise ValueError(f"wrong primary_id on {r['id']}")
            m, ids, mask = r["metadata"], r["input_ids"], r["loss_mask"]
            if m["sampling_params"]["chat_template_kwargs"]["enable_thinking"] is not False:
                raise ValueError(f"wrong reference mode on {r['id']}")
            p = m["usage"]["prompt_tokens"]
            n = len(ids)
            if not 0 < p < n or n - p != m["usage"]["completion_tokens"] or mask != [0]*p + [1]*(n-p):
                raise ValueError(f"malformed loss boundary on {r['id']}")
            natural = m["finish_reason"] == "stop"
            eos = ids[-1] in (2, 68, 72)  # target generation_config.json
            val_flag, cohort = split(conv, heldout)
            batch.append((conv, turn, n, p, natural, eos, val_flag, cohort,
                          stable("off", r["id"]), pos, len(line)))
            pos += len(line)
            counts["rows"] += 1
            counts["natural"] += natural
            counts["complete_within_8192"] += natural and n <= 8192
            counts["terminal_eos"] += eos
            if len(batch) >= 4096:
                db.executemany("INSERT INTO rows VALUES (?,?,?,?,?,?,?,?,?,?,?)", batch)
                batch.clear()
        db.executemany("INSERT INTO rows VALUES (?,?,?,?,?,?,?,?,?,?,?)", batch)
    db.execute("CREATE INDEX features ON rows(val,cohort,n,p,tie) WHERE natural=1")
    report = {"source": str(path), "source_sha256": digest.hexdigest(), "val_ids": str(val_ids),
              "val_ids_sha256": hashlib.sha256(val).hexdigest(), "heldout_conversations": len(heldout),
              "conversation_partition": "any historic validation turn holds out the entire conversation",
              **counts, "job": os.getenv("SLURM_JOB_ID")}
    db.execute("CREATE TABLE provenance (report TEXT NOT NULL)")
    db.execute("INSERT INTO provenance VALUES (?)", (json.dumps(report),))
    db.commit()
    db.close()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("val_ids", type=Path)
    parser.add_argument("index", type=Path)
    args = parser.parse_args()
    if args.index.exists():
        raise FileExistsError(args.index)
    with tempfile.TemporaryDirectory(dir=args.index.parent) as temp:
        staging = Path(temp) / "off.sqlite"
        report = build(args.source, args.val_ids, staging)
        if report["rows"] != 1751728:
            raise ValueError(f"wrong full reference row count: {report['rows']}")
        os.link(staging, args.index)
        print(json.dumps(report, indent=2), flush=True)
