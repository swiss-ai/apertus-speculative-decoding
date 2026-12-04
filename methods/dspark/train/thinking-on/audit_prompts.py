"""Check source turn numbering against all existing off-mode row IDs."""

import argparse
import collections
import json
import sqlite3
from pathlib import Path


def audit(root):
    connection = sqlite3.connect(f"file:{root}/source/off.sqlite?mode=ro", uri=True)
    historic = {key: (n, lo, hi) for key, n, lo, hi in connection.execute(
        "SELECT conv,COUNT(*),MIN(turn),MAX(turn) FROM rows GROUP BY conv")}
    source = root / "source/prompts"
    counts, roles = collections.Counter(), collections.Counter()
    maxima = collections.Counter()
    empty_affected = []
    for path in sorted((source / "parts").glob("part-*.jsonl")):
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                key = counts["conversations"]
                if row["id"] != f"opb-{key:07d}":
                    raise ValueError(f"unexpected input order at {key}")
                literal = [m for m in row["conversations"] if m["from"] in ("user", "human")]
                turns = [m for m in literal if m["value"]]
                roles.update(m["from"] for m in row["conversations"])
                counts["conversations"] += 1
                counts["literal_user_turns"] += len(literal)
                counts["nonempty_user_turns"] += len(turns)
                counts["empty_user_turns"] += len(literal) - len(turns)
                if not turns or any(not isinstance(t["value"], str) for t in turns):
                    raise ValueError(f"unsupported user content at {key}")
                maxima["max_user_chars"] = max(maxima["max_user_chars"], *(len(t["value"]) for t in turns))
                maxima["max_user_turns"] = max(maxima["max_user_turns"], len(turns))
                if key not in historic:
                    counts["conversations_without_historical_output"] += 1
                    continue
                n, lo, hi = historic.pop(key)
                if lo != 0 or hi != n - 1 or n > len(turns):
                    raise ValueError(f"historical generated turns misaligned with nonempty source turns for {key}")
                counts["off_rows_mapped_to_source"] += n
                if len(literal) != len(turns):
                    empty_affected.append({"primary_id": row["id"], "historic_rows": n,
                                           "literal": len(literal), "nonempty": len(turns)})
    if historic or counts["conversations"] != 1358781 or counts["off_rows_mapped_to_source"] != 1751728:
        raise ValueError(f"population disagreement: {counts}")
    return {**counts, **maxima, "roles": roles, "empty_affected_historic_conversations": empty_affected,
            "alignment": "Both 7046ac6 and the on-generator number nonempty human/user turns from zero. "
                         "All historical IDs map contiguously to that source prefix."}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("campaign", type=Path)
    args = ap.parse_args()
    evidence = audit(args.campaign)
    final = args.campaign / "source/turn-audit.json"
    with final.open("x") as out:
        json.dump(evidence, out, indent=2, sort_keys=True)
    print(json.dumps({k: v for k, v in evidence.items() if k != "empty_affected_historic_conversations"}))
