"""Verify the user-token suffix of every historical row affected by an empty source turn."""

import argparse
import collections
import json
import sqlite3
from pathlib import Path


def verify(campaign, model):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=True)
    user_id = tokenizer.convert_tokens_to_ids("<|user_start|>")
    audit = json.loads((campaign / "source/turn-audit.json").read_text())
    groups = collections.defaultdict(dict)
    for entry in audit["empty_affected_historic_conversations"]:
        conv = int(entry["primary_id"][4:])
        groups[conv // 5308][conv] = entry
    db = sqlite3.connect(f"file:{campaign}/source/off.sqlite?mode=ro", uri=True)
    ref = json.loads(db.execute("SELECT report FROM provenance").fetchone()[0])
    checked = 0
    with open(ref["source"], "rb") as old:
        for part, convs in groups.items():
            with (campaign / f"source/prompts/parts/part-{part:03d}.jsonl").open() as prompts:
                for line in prompts:
                    src = json.loads(line)
                    conv = int(src["id"][4:])
                    if conv not in convs:
                        continue
                    turns = [
                        m["value"]
                        for m in src["conversations"]
                        if m["from"] in ("user", "human") and m["value"]
                    ]
                    for idx, pos, size in db.execute(
                        "SELECT turn,pos,size FROM rows WHERE conv=? ORDER BY turn", (conv,)
                    ):
                        old.seek(pos)
                        sample = json.loads(old.read(size))
                        prompt = sample["input_ids"][: sample["metadata"]["usage"]["prompt_tokens"]]
                        rendered = tokenizer.apply_chat_template(
                            [{"role": "user", "content": turns[idx]}],
                            tokenize=False,
                            enable_thinking=False,
                            add_generation_prompt=True,
                        )
                        fresh = tokenizer.encode(rendered, add_special_tokens=False)
                        # The user delimiter and the final assistant prefix have identical
                        # meaning following a longer history and in a standalone rendering.
                        fs = len(fresh) - 1 - fresh[::-1].index(user_id)
                        ps = len(prompt) - 1 - prompt[::-1].index(user_id)
                        if fresh[fs:] != prompt[ps:]:
                            raise ValueError(
                                f"historical user mismatch: {src['id']}_gen{idx}"
                            )
                        checked += 1
    if checked != sum(e["historic_rows"] for entries in groups.values() for e in entries.values()):
        raise ValueError("some affected historical rows were not checked")
    return {
        "empty_user_turns": audit["empty_user_turns"],
        "affected_historical_conversations": sum(map(len, groups.values())),
        "verified_historical_user_token_suffixes": checked,
        "mismatches": 0,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("campaign", type=Path)
    p.add_argument("model", type=Path)
    args = p.parse_args()
    result = verify(args.campaign, args.model)
    print(json.dumps(result))
    (args.campaign / "source/empty-turn-token-alignment.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
