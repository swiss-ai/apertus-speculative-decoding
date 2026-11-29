"""Compare matching greedy captures and retain numeric first-divergence diagnostics."""

import math

from matrix_inputs import ARMS, PAIRINGS, PROMPT_HASH, SAMPLES, TOKENIZER_HASH, read, require

CONTRACT = ("round", "prompts_sha256", "target_config_sha256", "tokenizer_sha256", "sampling")


def capture(path, arm, round_number, forbidden):
    meta = read(path / "capture.json")
    backend, _, k = arm.partition("-k")
    expected_backend = {"compact": "recover", "snapshot": "snapshot", "plain": "plain"}[backend]
    require(
        meta["arm"] == expected_backend
        and meta["round"] == round_number
        and meta["repeats"] == 2
        and meta["prompts_sha256"] == PROMPT_HASH
        and meta["tokenizer_sha256"] == TOKENIZER_HASH
        and (not k or meta["configured_depth"] == int(k)),
        "greedy capture identity changed",
    )
    prompts = list(range(SAMPLES * round_number, SAMPLES * (round_number + 1)))
    sampling = meta["sampling"]
    require(
        sampling["temperature"] == 0
        and sampling["top_p"] == 1
        and sampling["max_tokens"] == 64
        and sampling["stop_token_ids"] == [12]
        and sampling["logprobs"] == 2,
        "greedy sampling contract changed",
    )
    rows = [read(path / f"repeat-{i}.json") for i in range(2)]
    for rep in rows:
        require([r["idx"] for r in rep] == prompts, "greedy prompt identities changed")
        require(
            all(
                0 < len(r["ids"]) == len(r["selected_logp"]) == len(r["top_logp"]) <= 64
                and forbidden.isdisjoint(r["ids"])
                for r in rep
            ),
            "malformed or unmasked greedy continuation",
        )
    return meta, rows


def top_two(distribution):
    items = [
        (key, value)
        for key, value in (distribution or {}).items()
        if isinstance(value, (float, int)) and math.isfinite(value)
    ]
    return sorted(items, key=lambda item: item[1], reverse=True)[:2]


def compare(left, right):
    deltas = []
    splits = []
    for a, b in zip(left, right, strict=True):
        first = next(
            (i for i, (x, y) in enumerate(zip(a["ids"], b["ids"], strict=False)) if x != y),
            min(len(a["ids"]), len(b["ids"])),
        )
        deltas.extend(
            abs(x - y)
            for x, y in zip(
                a["selected_logp"][:first],
                b["selected_logp"][:first],
                strict=True,
            )
        )
        if first == len(a["ids"]) == len(b["ids"]):
            continue
        split = {"prompt_idx": a["idx"], "token_position": first}
        if first < min(len(a["ids"]), len(b["ids"])):
            left_top = top_two(a["top_logp"][first])
            right_top = top_two(b["top_logp"][first])
            if len(left_top) == len(right_top) == 2:
                split.update(
                    same_top_two={token for token, _ in left_top}
                    == {token for token, _ in right_top},
                    left_top_two_gap=left_top[0][1] - left_top[1][1],
                    right_top_two_gap=right_top[0][1] - right_top[1][1],
                )
        splits.append(split)
    return {
        "exact_sequence_matches": len(left) - len(splits),
        "prompt_count": len(left),
        "first_divergences": splits,
        "max_common_prefix_selected_logp_delta": max(deltas, default=None),
    }


def greedy_report(root, round_number, forbidden, serial=False):
    captures = {arm: capture(root / arm / "greedy", arm, round_number, forbidden) for arm in ARMS}
    if serial:
        captures["plain"] = capture(root / "plain-long/greedy", "plain", round_number, forbidden)
        require(
            all(
                meta["concurrency"] == 1 and meta["data_parallel_rank"] == 0
                for meta, _ in captures.values()
            ),
            "serial comparison requires one request at a time on rank 0",
        )
    reference = captures[ARMS[0]][0]
    require(
        all(all(meta[key] == reference[key] for key in CONTRACT) for meta, _ in captures.values()),
        "greedy capture inputs differ",
    )
    pairs = PAIRINGS + tuple(("plain", a) for a in ARMS if serial)
    return {
        "scope": "two greedy repeats on common prompts, up to 64 tokens",
        "routing": "serial on rank 0" if serial else "concurrent data parallel",
        "plain_reference_included": serial,
        "self_repeat": {arm: compare(*rows) for arm, (_, rows) in captures.items()},
        "same_repeat_pairs": {
            f"{right}_vs_{left}": [
                compare(a, b) for a, b in zip(captures[left][1], captures[right][1], strict=True)
            ]
            for left, right in pairs
        },
    }
