"""Check matched Chonk deployments on identical short, masked, greedy continuations."""

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import time
import urllib.request
from pathlib import Path


def get(url, body=None, *, headers=None):
    data = None if body is None else json.dumps(body).encode()
    request_headers = {"Content-Type": "application/json"}
    request_headers.update(headers or {})
    req = urllib.request.Request(url, data=data, headers=request_headers)
    with urllib.request.urlopen(req, timeout=300) as response:
        return response.read()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rates(text, depth=3):
    offered = [0] * depth
    taken = [0] * depth
    n_drafts = attempted = accepted = 0
    for line in text.splitlines():
        name = line.split("{", 1)[0]
        if name == "vllm:spec_decode_num_drafts_total":
            n_drafts += int(float(line.rsplit(" ", 1)[1]))
        elif name == "vllm:spec_decode_num_draft_tokens_total":
            attempted += int(float(line.rsplit(" ", 1)[1]))
        elif name == "vllm:spec_decode_num_accepted_tokens_total":
            accepted += int(float(line.rsplit(" ", 1)[1]))
        elif name in (
            "vllm:spec_decode_num_draft_tokens_per_pos_total",
            "vllm:spec_decode_num_accepted_tokens_per_pos_total",
        ):
            index = int(re.search(r'position="([0-9]+)"', line)[1])
            if index >= depth:
                raise ValueError(f"Draft counter position {index} exceeds configured depth {depth}")
            counts = taken if "accepted" in name else offered
            counts[index] += int(float(line.rsplit(" ", 1)[1]))
    return [n_drafts, attempted, accepted, *offered, *taken]


def draft_statistics(before, after, depth, *, plain=False):
    drafts, attempted, accepted, *positions = [
        b - a for a, b in zip(rates(before, depth), rates(after, depth), strict=True)
    ]
    offered, taken = positions[:depth], positions[depth:]

    def histogram(cumulative):
        counts = [drafts, *cumulative, 0]
        return [a - b for a, b in zip(counts[:-1], counts[1:], strict=True)]

    verified_hist = histogram(offered)
    accepted_hist = histogram(taken)
    if not plain:
        if drafts <= 0 or offered[-1] <= 0:
            raise ValueError("No observed verification at the configured depth")
        if (
            attempted != sum(offered)
            or accepted != sum(taken)
            or min(min(verified_hist), min(accepted_hist)) < 0
            or any(a > b for a, b in zip(taken, offered, strict=True))
        ):
            raise ValueError("Inconsistent draft and acceptance counters")

    return dict(
        configured_depth=depth,
        draft_steps=drafts,
        draft_tokens=attempted,
        accepted_tokens=accepted,
        verified_depth_histogram=verified_hist,
        accepted_prefix_hist=accepted_hist,
        shortened_draft_steps=drafts - offered[-1],
        all_drafts_configured_depth=verified_hist[-1] == drafts if drafts else None,
        all_drafts_three_tokens=depth >= 3 and verified_hist[3] == drafts if drafts else None,
    )


def capture(args):
    from tokenizers import Tokenizer

    os.umask(0o077)
    args.output.mkdir(parents=True, exist_ok=False)
    tok_path = args.target / "tokenizer.json"
    tok = Tokenizer.from_file(str(tok_path))
    manifest = json.loads(args.prompts.read_text())
    forbidden = set(manifest["forbidden_token_ids"])
    mask = [tok.decode([t], skip_special_tokens=False) for t in sorted(forbidden)]
    assert len(forbidden) == len(set(mask)) == 120
    assert all(
        tok.encode(w, add_special_tokens=False).ids == [i]
        for i, w in zip(sorted(forbidden), mask, strict=True)
    )
    start = 16 * args.round
    prompts = manifest["prompts"][start : start + 16]
    assert len(prompts) == 16
    rank = getattr(args, "serial_rank", None)
    concurrency = len(prompts) if rank is None else 1
    headers = {} if rank is None else {"X-data-parallel-rank": str(rank)}
    body_params = dict(
        temperature=0,
        top_p=1,
        max_tokens=64,
        stop_token_ids=[12],
        skip_special_tokens=False,
        return_token_ids=True,
        logprobs=2,
        return_tokens_as_token_ids=True,
    )

    def greedy(p):
        body = dict(
            model=args.model,
            prompt=p["ids"],
            seed=20261129 + p["idx"] * 16,
            bad_words=mask,
            **body_params,
        )
        result = json.loads(get(args.base_url + "/v1/completions", body, headers=headers))
        choice = result["choices"][0]
        ids = choice["token_ids"]
        assert len(ids) == result["usage"]["completion_tokens"] and ids
        assert result["usage"]["prompt_tokens"] == len(p["ids"])
        assert forbidden.isdisjoint(ids)
        assert choice["finish_reason"] in ("stop", "length")
        logprob = choice["logprobs"]
        top = logprob["top_logprobs"]
        picked = logprob["token_logprobs"]
        assert len(picked) == len(top) == len(ids)
        return dict(idx=p["idx"], ids=ids, selected_logp=picked, top_logp=top)

    before = get(args.base_url + "/metrics").decode()
    (args.output / "before.prom").write_text(before)
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        for repeat in range(2):
            batch = list(pool.map(greedy, prompts))
            rows.append(batch)
            (args.output / f"repeat-{repeat}.json").write_text(json.dumps(batch))
    # The dedicated server flushes its counters on a delayed logging interval.
    time.sleep(12)
    after = get(args.base_url + "/metrics").decode()
    (args.output / "after.prom").write_text(after)
    meta = dict(
        arm=args.arm,
        round=args.round,
        prompts_sha256=sha(args.prompts),
        target_config_sha256=sha(args.target / "config.json"),
        tokenizer_sha256=sha(tok_path),
        sampling=body_params,
        repeats=len(rows),
        concurrency=concurrency,
        data_parallel_rank=rank,
        **draft_statistics(before, after, args.depth, plain=args.arm == "plain"),
    )
    (args.output / "capture.json").write_text(json.dumps(meta, indent=2) + "\n")


def compare(args):
    captures = []
    for arm, path in (
        ("plain", args.plain),
        ("snapshot", args.snapshot),
        ("recover", args.recover),
    ):
        if path is None:
            continue
        meta = json.loads((path / "capture.json").read_text())
        if meta["arm"] != arm:
            raise ValueError(f"Expected {arm} capture")
        repeats = [json.loads((path / f"repeat-{i}.json").read_text()) for i in range(2)]
        captures.append((meta, repeats))
    fields = ("round", "prompts_sha256", "target_config_sha256", "tokenizer_sha256", "sampling")
    for k in fields:
        if any(meta[k] != captures[0][0][k] for meta, _ in captures):
            raise ValueError(f"Unmatched capture field {k}")
    for k in ("concurrency", "data_parallel_rank"):
        if len({meta[k] for meta, _ in captures if k in meta}) > 1:
            raise ValueError(f"Unmatched capture field {k}")
    if len({meta.get("configured_depth", 3) for meta, _ in captures if meta["arm"] != "plain"}) > 1:
        raise ValueError("Unmatched speculative depth between snapshot and replay")
    reference = captures[0][1][0]
    report = {
        "scope": "two greedy repeats on 16 common prompts, up to 64 tokens",
        "reference": captures[0][0]["arm"],
        "arms": {},
    }
    for meta, repeats in captures:
        divergences = []
        ref_deltas = []
        repeat_deltas = []
        for rep, rows in enumerate(repeats):
            for a, b in zip(reference, rows, strict=True):
                if a["idx"] != b["idx"]:
                    raise ValueError("Prompt order changed")
                common = min(len(a["ids"]), len(b["ids"]))
                first = next((i for i in range(common) if a["ids"][i] != b["ids"][i]), common)
                if first < common or len(a["ids"]) != len(b["ids"]):
                    divergences.append(
                        dict(
                            repeat=rep,
                            prompt_idx=a["idx"],
                            token_pos=first,
                            reference_top=a["top_logp"][first : first + 1],
                            arm_top=b["top_logp"][first : first + 1],
                        )
                    )
                ref_deltas.extend(
                    abs(x - y)
                    for x, y in zip(
                        a["selected_logp"][:first], b["selected_logp"][:first], strict=True
                    )
                )
        for a, b in zip(*repeats, strict=True):
            for i, (x, y) in enumerate(zip(a["ids"], b["ids"], strict=False)):
                if x != y:
                    break
                repeat_deltas.append(abs(a["selected_logp"][i] - b["selected_logp"][i]))
        report["arms"][meta["arm"]] = dict(
            first_divergences=divergences,
            max_common_prefix_selected_logp_delta=max(ref_deltas, default=None),
            max_within_arm_repeat_logp_delta=max(repeat_deltas, default=None),
            draft_tokens=meta["draft_tokens"],
            accepted_prefix_hist=meta["accepted_prefix_hist"],
            all_drafts_three_tokens=meta["all_drafts_three_tokens"],
            **{
                key: meta.get(key)
                for key in (
                    "configured_depth",
                    "draft_steps",
                    "accepted_tokens",
                    "verified_depth_histogram",
                    "shortened_draft_steps",
                    "all_drafts_configured_depth",
                    "concurrency",
                    "data_parallel_rank",
                )
            },
        )
    report["greedy_passed"] = all(
        not value["first_divergences"] for value in report["arms"].values()
    )
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    if not report["greedy_passed"]:
        raise SystemExit("Greedy divergence: inspect the report before running timed comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(required=True)
    cli = actions.add_parser("capture")
    cli.set_defaults(run=capture)
    cli.add_argument("--base-url", required=True)
    cli.add_argument("--model", required=True)
    cli.add_argument("--target", type=Path, required=True)
    cli.add_argument("--prompts", type=Path, required=True)
    cli.add_argument("--round", type=int, default=6)
    cli.add_argument("--depth", type=int, default=3, choices=(1, 2, 3, 5, 7))
    cli.add_argument(
        "--serial-rank", type=int, choices=(0,), help="send one request at a time to rank 0"
    )
    cli.add_argument("--arm", choices=("plain", "snapshot", "recover"), required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli = actions.add_parser("compare")
    cli.set_defaults(run=compare)
    cli.add_argument("--plain", type=Path, help="optional serial-target reference")
    for argument in ("snapshot", "recover", "output"):
        cli.add_argument("--" + argument, type=Path, required=True)
    args = parser.parse_args()
    args.run(args)
