"""Run and verify Chonk's forced-prefix score fixtures on isolated servers."""

import argparse
import json
import urllib.request
from pathlib import Path

from chonk_prefix_cases import (
    ARMS,
    MAX_ABS,
    MAX_RMS,
    PINNED_FILES,
    PINNED_VLLM,
    PROMPT,
    digest,
    fixture_groups,
    read,
    require,
    write,
)


def prepare(root, arm, tokenizer):
    from tokenizers import Tokenizer

    root.mkdir(mode=0o700)
    tok = Tokenizer.from_file(str(tokenizer))
    prompt = tok.encode(PROMPT, add_special_tokens=False).ids
    candidates = [
        tok.encode(word, add_special_tokens=False).ids for word in (" the", " and", " is", " to")
    ]
    tokens = list(dict.fromkeys(ids[0] for ids in candidates if len(ids) == 1))[:2]
    require(len(tokens) == 2, "Expected two distinct single-token replacements")
    cases = {}
    for group, rows in fixture_groups(ARMS[arm]).items():
        for index, (offered, accepted) in enumerate(rows):
            cases[f"chonk-prefix-{group}-{index}"] = {
                "offered": offered,
                "accepted": accepted,
                "prompt_ids": prompt,
                "forced_tokens": tokens,
            }
    write(root / "cases.json", cases)
    write(root / "fixture.json", {"arm": arm, "tokenizer_sha256": digest(tokenizer)})


def complete(url, request_id, prompts, max_tokens):
    body = {
        "model": "chonk",
        "request_id": request_id,
        "prompt": prompts,
        "max_tokens": max_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "return_token_ids": True,
    }
    request = urllib.request.Request(
        url + "/v1/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json", "X-data-parallel-rank": "0"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        data = json.load(response)
    require(data["id"] == f"cmpl-{request_id}", "The completion API replaced the request ID")
    choices = sorted(data["choices"], key=lambda x: x["index"])
    require(
        [c["index"] for c in choices] == list(range(len(prompts)))
        and all(
            c["finish_reason"] == "length" and len(c["token_ids"]) == max_tokens for c in choices
        ),
        "Missing or truncated diagnostic completion",
    )
    return [c["token_ids"] for c in choices]


def capture(root, url):
    cases = read(root / "cases.json")
    fixture = read(root / "fixture.json")
    answers = {}
    for group, rows in fixture_groups(ARMS[fixture["arm"]]).items():
        request_id = f"chonk-prefix-{group}"
        keys = [f"{request_id}-{i}" for i in range(len(rows))]
        outputs = complete(
            url,
            request_id,
            [cases[key]["prompt_ids"] for key in keys],
            max(accepted for _, accepted in rows) + 3,
        )
        answers.update(zip(keys, outputs, strict=True))
    write(root / "outputs.json", answers)


def prepare_plain(root):
    plain = root / "plain"
    plain.mkdir(mode=0o700)
    cases = {}
    pairs = {}
    for arm in ARMS:
        arm_root = root / arm
        fixture = read(arm_root / "fixture.json")
        require(fixture["arm"] == arm, f"Fixture identity changed for {arm}")
        answers = read(arm_root / "outputs.json")
        spec_cases = read(arm_root / "cases.json")
        require(answers.keys() == spec_cases.keys(), f"Incomplete speculation for {arm}")
        for key, case in spec_cases.items():
            accepted = case["accepted"]
            # Prefill emits token 0. Verify emits accepted drafts then a
            # replacement/bonus. The point after it uses that last token as input.
            replay_ids = answers[key][: accepted + 3]
            serial_keys = []
            for repeat in range(2):
                serial_key = f"{key}-{arm}-r{repeat}-0"
                cases[serial_key] = {
                    "prompt_ids": case["prompt_ids"],
                    "replay_ids": replay_ids,
                    "score_indices": [accepted + 1, accepted + 2],
                }
                serial_keys.append(serial_key)
            pairs[f"{arm}/{key}"] = serial_keys
    write(plain / "cases.json", cases)
    write(plain / "pairs.json", pairs)


def replay(root, url):
    cases = read(root / "cases.json")
    for key, case in cases.items():
        (ids,) = complete(
            url, key.removesuffix("-0"), [case["prompt_ids"]], len(case["replay_ids"])
        )
        require(ids == case["replay_ids"], f"Serial continuation changed for {key}")
    write(root / "completed.json", list(cases))


def score(root, key, stage, history):
    import numpy as np

    stem = f"{key}.{stage}"
    meta = read(root / f"{stem}.json")
    require(
        meta["case"] == key
        and meta["position"] == len(history) - 1
        and meta["history_ids"] == history,
        f"Scored a different token history: {root / stem}",
    )
    logits = np.fromfile(root / f"{stem}.f32", dtype="<f4")
    require(
        logits.size >= 2 and np.isfinite(logits).all(),
        f"Invalid vocabulary score row: {root / stem}",
    )
    return meta, logits.astype(np.float64)


def compare_scores(left, right):
    import numpy as np

    require(left.shape == right.shape, "Vocabulary dimensions differ")
    delta = left - right
    max_abs = float(np.max(np.abs(delta)))
    rms = float(np.sqrt(np.mean(delta**2)))
    centered = delta - delta.mean()
    return {
        "vocab_size": left.size,
        "max_abs": max_abs,
        "rms": rms,
        "mean_delta": float(delta.mean()),
        "centered_max_abs": float(np.max(np.abs(centered))),
        "centered_rms": float(np.sqrt(np.mean(centered**2))),
        "same_argmax": int(left.argmax()) == int(right.argmax()),
        "left_top_two_gap": float(np.ptp(np.partition(left, -2)[-2:])),
        "right_top_two_gap": float(np.ptp(np.partition(right, -2)[-2:])),
        "passed": max_abs <= MAX_ABS and rms <= MAX_RMS,
    }


def compare(root):
    plain = root / "plain"
    serial_cases = read(plain / "cases.json")
    require(read(plain / "completed.json") == list(serial_cases), "Incomplete serial repeats")
    pairs = read(plain / "pairs.json")
    k3 = {}
    for kind in ("full", "ragged"):
        path = root / "compact-k3" / f"kda-prefixes-{kind}.json"
        receipt = read(path)
        require(
            receipt["version"].split("+")[0] == "0.28.0"
            and receipt["accepted_draft_prefix_lengths"] == [0, 1, 2, 3]
            and len(receipt["layers"]) == 31
            and (
                kind == "full"
                or any(n < 4 for row in receipt["verified_query_lengths"] for n in row)
            ),
            f"Incomplete compact k=3 layer check: {kind}",
        )
        k3[kind] = digest(path)
    receipts = {}
    rows = []
    for arm in (*ARMS, "plain"):
        arm_root = root / arm
        worker_shas = {}
        for rank in range(4):
            receipt = arm_root / f"worker-{rank}.json"
            meta = read(receipt)
            require(
                meta["dp_rank"] == rank
                and {k: v["sha256"] for k, v in meta["source"].items()} == PINNED_FILES,
                f"Unexpected worker provenance for {arm} rank {rank}",
            )
            worker_shas[str(rank)] = digest(receipt)
        receipts[arm] = {
            "cases_sha256": digest(arm_root / "cases.json"),
            "worker_receipt_sha256": worker_shas,
        }
        if arm == "plain":
            continue
        cases = read(arm_root / "cases.json")
        answers = read(arm_root / "outputs.json")
        for group, expected in fixture_groups(ARMS[arm]).items():
            group_windows = []
            for i, (offered, accepted) in enumerate(expected):
                key = f"chonk-prefix-{group}-{i}"
                case = cases[key]
                require(
                    (case["offered"], case["accepted"]) == (offered, accepted),
                    f"Incorrect test fixture for {arm}/{key}",
                )
                result = {
                    "arm": arm,
                    "group": group,
                    "accepted": accepted,
                    "offered": offered,
                    "observation_is_terminal": len(answers[key]) == accepted + 3,
                }
                for stage, index in (("verify", accepted + 1), ("after", accepted + 2)):
                    history = case["prompt_ids"] + answers[key][:index]
                    spec, spec_logits = score(arm_root, key, stage, history)
                    serial_logits = []
                    for serial_key in pairs[f"{arm}/{key}"]:
                        serial, logits = score(plain, serial_key, str(index), history)
                        require(
                            serial["offered"] == serial["accepted"] == 0
                            and serial["verifier_inputs"] == [history[-1]],
                            f"Serial result was not a one-token forward: {serial_key}",
                        )
                        serial_logits.append(logits)
                    require(len(serial_logits) == 2, f"Missing serial repeat: {arm}/{key}")
                    if stage == "verify":
                        verify_trial(
                            spec,
                            answers[key],
                            offered,
                            accepted,
                            f"{arm}/{key}",
                        )
                        group_windows.append(spec["batch"])
                    else:
                        require(
                            spec["accepted"] == 0
                            and spec["verifier_inputs"][0] == history[-1]
                            and spec["batch"] > group_windows[-1],
                            f"Post-commit check targeted the wrong token: {arm}/{key}",
                        )
                        if group == "ragged" and result["observation_is_terminal"]:
                            require(
                                spec["offered"] == 1 and len(spec["verifier_inputs"]) == 2,
                                f"Expected a shortened terminal window: {arm}/{key}",
                            )
                        result["post_commit_offered"] = spec["offered"]
                    result[stage] = {
                        "serial_repeat": compare_scores(*serial_logits),
                        "against_serial": [compare_scores(spec_logits, x) for x in serial_logits],
                    }
                    snapshot = arm.replace("compact-", "snapshot-")
                    if arm.startswith("compact-") and snapshot in ARMS:
                        snapshot_root = root / snapshot
                        snapshot_meta = read(snapshot_root / f"{key}.{stage}.json")
                        same_history = snapshot_meta["history_ids"] == history
                        result[stage]["against_snapshot"] = (
                            compare_scores(
                                spec_logits, score(snapshot_root, key, stage, history)[1]
                            )
                            if same_history
                            else None
                        )
                rows.append(result)
            if group == "ragged":
                require(
                    len(set(group_windows)) == 1, f"Short and full rows did not batch for {arm}"
                )
    passed = all(
        check["passed"]
        for row in rows
        for stage in ("verify", "after")
        for check in [row[stage]["serial_repeat"], *row[stage]["against_serial"]]
    )
    write(
        root / "prefix-score-report.json",
        {
            "passed": passed,
            "vllm_commit": PINNED_VLLM,
            "max_abs_tolerance": MAX_ABS,
            "rms_tolerance": MAX_RMS,
            "receipts": receipts,
            "k3_layer_receipts": k3,
            "cases": rows,
        },
    )
    require(passed, "A full-vocabulary score comparison exceeded the declared tolerance")


def verify_trial(meta, output_ids, offered, accepted, label):
    inputs = meta["verifier_inputs"]
    committed = meta["output_tokens"]
    require(
        (meta["offered"], meta["accepted"]) == (offered, accepted)
        and len(inputs) == offered + 1
        and len(committed) == accepted + 1
        and inputs[: accepted + 1] == output_ids[: accepted + 1]
        and committed == output_ids[1 : accepted + 2]
        and (accepted == offered or committed[-1] != inputs[accepted + 1]),
        f"Observed verifier inputs and sampled outputs do not prove the forced prefix: {label}",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    args = commands.add_parser("prepare")
    args.add_argument("root", type=Path)
    args.add_argument("arm", choices=ARMS)
    args.add_argument("tokenizer", type=Path)
    for action in ("capture", "replay"):
        args = commands.add_parser(action)
        args.add_argument("root", type=Path)
        args.add_argument("url")
    for action in ("prepare-plain", "compare"):
        commands.add_parser(action).add_argument("root", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root, args.arm, args.tokenizer)
    elif args.action == "capture":
        capture(args.root, args.url)
    elif args.action == "replay":
        replay(args.root, args.url)
    elif args.action == "prepare-plain":
        prepare_plain(args.root)
    else:
        compare(args.root)


if __name__ == "__main__":
    main()
