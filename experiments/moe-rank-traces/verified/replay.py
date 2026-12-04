"""Replay equal-budget local prefix swaps on Doubleword's recorded verification cohorts."""

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pyarrow
import pyarrow.parquet as pq

KEY = ("prompt_idx", "turn", "round_idx")
CONSTANTS = ("model", "speculator", "config", "category")
PLACEMENTS = ("contiguous", "round_robin")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def column(table, name):
    return table[name].to_numpy()


def read_trace(directory, spec):
    for name, digest in spec["sha256"].items():
        require(file_sha(directory / name) == digest, f"incorrect source digest for {name}")
    route = np.load(directory / "routing.npy", mmap_mode="r", allow_pickle=False)
    meta, acc, conf = [
        pq.read_table(directory / f"{name}.parquet")
        for name in ("routing_meta", "acceptance", "speculator")
    ]
    width = int(json.loads((directory / "stats.json").read_text())["width"]) + 1
    deepseek = spec["path"].startswith("deepseek-v4-flash/")
    geometry = (4, 43, 6) if deepseek else (16, 40, 8)
    require((width, *route.shape[1:]) == geometry, "unexpected verification geometry")
    require(route.dtype == np.uint8 and len(meta) == len(route) == width * len(acc), "route shape")
    for field in CONSTANTS:
        common = meta[field].unique().to_pylist()
        require(len(common) == 1, "mixed source " + field)
        require(all(t[field].unique().to_pylist() == common for t in (acc, conf)), "mixed banks")
    require(np.array_equal(column(meta, "routing_idx"), np.arange(len(meta))), "route index order")
    require(np.all(column(meta, "position").reshape(-1, width) == np.arange(width)), "slot order")

    def one_per_request(field):
        data = column(meta, field).reshape(-1, width)
        require(np.all(data == data[:, :1]), f"{field} changes inside one request")
        return data[:, 0]

    order = [(field, "ascending") for field in KEY]
    acc, conf = acc.sort_by(order), conf.sort_by(order)
    require(len(acc) == len(conf), "missing confidence rows")
    for key in KEY:
        require(np.array_equal(column(acc, key), column(conf, key)), "confidence key mismatch")
    keys = list(zip(*(column(acc, key).tolist() for key in KEY), strict=True))
    index = {key: i for i, key in enumerate(keys)}
    route_keys = list(zip(*(one_per_request(key).tolist() for key in KEY), strict=True))
    require(len(set(route_keys)) == len(index) == len(keys), "duplicate request-round keys")
    lookup = np.array([index[key] for key in route_keys])
    accepted = column(acc, "accept")[lookup]
    require(np.all((accepted >= 0) & (accepted < width)), "invalid accepted prefix")
    mask = np.arange(width)[None, :] <= accepted[:, None]
    require(
        np.array_equal(column(meta, "accepted").reshape(-1, width), mask), "routed mask mismatch"
    )
    for j in range(width - 1):
        require(np.array_equal(column(acc, f"acc{j}")[lookup], accepted > j), "bank mask mismatch")
    probabilities = np.column_stack([column(conf, f"conf{j}")[lookup] for j in range(width - 1)])
    require(np.all((probabilities >= 0) & (probabilities <= 1)), "invalid draft confidence")
    request_idx = one_per_request("request_idx")
    block = one_per_request("routing_block_idx")
    boundaries = np.r_[0, 1 + np.flatnonzero(block[1:] != block[:-1]), len(block)]
    require(np.array_equal(block[boundaries[:-1]], np.arange(len(boundaries) - 1)), "block order")
    route_index = {key: i for i, key in enumerate(route_keys)}
    prior = np.array([route_index.get((p, t, r - 1), -1) for p, t, r in route_keys])
    available = prior >= 0
    require(np.all(block[prior[available]] < block[available]), "noncausal anchor order")
    # Validate all layer routes, including proposals that failed verification. uint8 binds the
    # expert range to [0, 255]. Repeated IDs invalidate a top-k selection.
    valid = np.empty(len(route), dtype=bool)
    invalid_by_layer = np.zeros(route.shape[1], dtype=int)
    for start in range(0, len(route), 4096):
        sorted_ids = np.sort(route[start : start + 4096], axis=-1)
        distinct = np.all(sorted_ids[:, :, 1:] != sorted_ids[:, :, :-1], axis=-1)
        invalid_by_layer += (~distinct).sum(axis=0)
        valid[start : start + len(distinct)] = distinct.all(axis=1)
    valid = valid.reshape(-1, width)
    groups = {}
    invalid_blocks = 0
    for i, (a, b) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
        require(np.array_equal(request_idx[a:b], np.arange(b - a)), "request order")
        require(len({key[:2] for key in route_keys[a:b]}) == b - a, "request repeated in block")
        if not valid[a:b].all():
            invalid_blocks += 1
            continue
        if b - a >= 2 and available[a:b].all() and valid[prior[a:b], 0].all():
            groups[i] = (a, b)
    checks = {
        "prompts": len({key[0] for key in route_keys}),
        "request_rounds": len(keys),
        "blocks": len(boundaries) - 1,
        "width": width,
        "routed_slots": len(route),
        "layers": route.shape[1],
        "experts_per_slot_layer": route.shape[2],
        "invalid_topk_slot_layers_per_layer": invalid_by_layer.tolist(),
        "blocks_with_invalid_routing": invalid_blocks,
        "eligible_blocks": len(groups),
    }
    return (
        route.reshape(-1, width, *route.shape[1:]),
        probabilities,
        accepted,
        prior,
        groups,
        checks,
    )


def rank_prefixes(survival, budget):
    """Allocate anchor-inclusive widths for monotone per-depth survival scores."""
    n, depth = survival.shape
    selected = np.argsort(-survival.ravel(), kind="stable")[: budget - n]
    return 1 + np.bincount(selected // depth, minlength=n)


def local_widths(probabilities):
    n, depth = probabilities.shape
    width = depth + 1
    survival = np.cumprod(probabilities, axis=1)
    base = rank_prefixes(survival, n * (width // 2))
    options = [base]
    for step in sorted({1, width // 4}):
        for donor in np.flatnonzero(base > step):
            for receiver in np.flatnonzero(base + step <= width):
                if donor != receiver:
                    alternative = base.copy()
                    alternative[donor] -= step
                    alternative[receiver] += step
                    options.append(alternative)
    widths = np.stack(options)
    expected = np.c_[np.ones(n), 1 + survival.cumsum(axis=1)]
    progress = expected[np.arange(n), widths - 1].sum(axis=1)
    return widths, progress


def expert_union(routes, widths):
    shifts = np.left_shift(np.uint64(1), (routes % 64).astype(np.uint64))
    total = np.zeros(len(widths), dtype=int)
    for lane in range(4):
        masks = np.bitwise_or.reduce(np.where(routes // 64 == lane, shifts, 0), axis=-1)
        prefixes = np.bitwise_or.accumulate(masks, axis=1)
        chosen = prefixes[np.arange(len(routes)), widths - 1]
        union = np.bitwise_or.reduce(chosen, axis=1)
        total += np.bitwise_count(union).sum(axis=1, dtype=np.int64)
    return total


def busiest(rank_zero, assignments):
    return np.maximum(rank_zero, assignments - rank_zero).sum(axis=1)


def on_rank_zero(ids, placement):
    return ids < 128 if placement == "contiguous" else (ids % 2 == 0)


def replay_block(routes, last_anchors, probabilities, accepted):
    widths, predicted = local_widths(probabilities)
    n, _, _, k = routes.shape
    commits = np.minimum(widths, 1 + accepted).sum(axis=1)
    union = expert_union(routes, widths)
    matched = (commits == commits[0]) & (np.abs(union - union[0]) <= 0.005 * union[0])
    plausible = predicted >= 0.99 * predicted[0]
    row = {
        "requests": n,
        "slots": int(widths[0].sum()),
        "options": len(widths),
        "matched_alternatives": int(matched.sum() - 1),
        "committed": int(commits[0]),
        "baseline_expert_union": int(union[0]),
    }
    assignments = row["slots"] * k
    for placement in PLACEMENTS:
        prior_counts = on_rank_zero(last_anchors, placement).sum(axis=-1)
        estimated = busiest(widths @ prior_counts, assignments)
        causal_choices = np.flatnonzero(plausible)
        # Baseline has index zero and wins ties. The policy never sees the current routes.
        causal = causal_choices[np.argmin(estimated[causal_choices])]
        per_request = np.cumsum(on_rank_zero(routes, placement).sum(axis=-1), axis=1)
        totals = per_request[np.arange(n), widths - 1].sum(axis=1)
        costs = busiest(totals, assignments)
        ora_choices = np.flatnonzero(matched)
        oracle = ora_choices[np.argmin(costs[ora_choices])]
        row.update(
            {
                f"{placement}_baseline_load": int(costs[0]),
                f"{placement}_causal_load": int(costs[causal]),
                f"{placement}_oracle_load": int(costs[oracle]),
                f"{placement}_causal_committed": int(commits[causal]),
                f"{placement}_causal_expert_union": int(union[causal]),
                f"{placement}_causal_swapped": int(causal != 0),
            }
        )
    return row


def run(data, output):
    manifest_path = Path(__file__).with_name("inputs.json")
    manifest = json.loads(manifest_path.read_text())
    summary = {
        "input_manifest_sha256": file_sha(manifest_path),
        "numpy": np.__version__,
        "pyarrow": pyarrow.__version__,
        "python": platform.python_version(),
        "slices": {},
    }
    output.mkdir()
    for name, spec in manifest["slices"].items():
        routes, prob, accepted, prior, groups, checks = read_trace(data / spec["path"], spec)

        def ordering(i, slice_name=name):
            return hashlib.sha256(f"{slice_name}:{i}".encode()).digest()

        rows = []
        for i in sorted(groups, key=ordering)[:1500]:
            a, b = groups[i]
            rows.append(
                {
                    "routing_block_idx": i,
                    **replay_block(routes[a:b], routes[prior[a:b], 0], prob[a:b], accepted[a:b]),
                }
            )
        if rows:
            with (output / f"{name}-blocks.csv").open("x", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        totals = {}
        if rows:
            totals = {k: sum(row[k] for row in rows) for k in rows[0] if k != "routing_block_idx"}
        summary["slices"][name] = checks | {
            "sampled_blocks": len(rows),
            "totals": totals,
            "blocks_with_matched_alternative": sum(r["matched_alternatives"] > 0 for r in rows),
        }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input_root", type=Path)
    cli.add_argument("new_output_root", type=Path)
    opts = cli.parse_args()
    run(opts.input_root, opts.new_output_root)
