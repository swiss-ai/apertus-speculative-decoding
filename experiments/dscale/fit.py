"""Fit one frozen predictor per target and pool matched offline allocation outcomes."""

import argparse
import json
from collections import Counter, deque
from pathlib import Path

import numpy as np
import torch
from dvl import FEATURES, dcut_acceptance, loss, outcomes, predictor, with_context

SEED = 20261204
WORKLOADS = ("math-gsm8k", "probe-humaneval")


def cohorts(streams, concurrency=8):
    waiting = deque((key, 0, len(y)) for key, (_, y) in sorted(streams.items()) if len(y))
    active = []
    while waiting or active:
        while len(active) < concurrency and waiting:
            active.append(waiting.popleft())
        yield [(key, offset) for key, offset, _ in active]
        active = [
            (key, offset + 1, length) for key, offset, length in active if offset + 1 < length
        ]


def split_rows(streams, keys):
    selected = {key: streams[key] for key in keys}
    batches = []
    for requests in cohorts(selected):
        f = np.stack([selected[key][0][offset] for key, offset in requests])
        y = [selected[key][1][offset] for key, offset in requests]
        batches.append((with_context(torch.from_numpy(f), len(y)), torch.tensor(y).long()))
    return batches


def metrics(counts):
    n, full = counts["steps"], counts["full"]
    metrics = {}
    for policy in ("seed", "uniform", "dvl", "ranked", "dcut_at_8", "oracle"):
        metrics[policy] = {
            "accepted_drafts": counts[policy],
            "retention": counts[policy] / full if full else None,
            "committed_per_request_step": (n + counts[policy]) / n,
            "slots_per_request": counts["seed_slots" if policy == "seed" else "budget"] / n,
        }
    return {"counts": dict(counts), "policies": metrics}


def regression(scores, labels):
    result = {}
    truth = np.concatenate(labels)
    raw = np.concatenate(scores)
    total = np.sum((truth - truth.mean()) ** 2)
    for name, q in (("raw", raw), ("cummin", np.minimum.accumulate(raw, axis=1))):
        error = q.sum(axis=1) - truth
        result[name] = {
            "mae": float(np.abs(error).mean()),
            "r2": float(1 - np.sum(error**2) / total) if total > 0 else None,
        }
    return result


def evaluate(net, mu, std, test):
    result = {}
    pooled = Counter()
    pooled_q, pooled_y = [], []
    with torch.no_grad():
        for workload, batches in test.items():
            counts, scores, labels = Counter(), [], []
            for f, target in batches:
                probability = net((f - mu) / std).sigmoid().numpy()
                counts.update(outcomes(probability, target.numpy()))
                counts["dcut_at_8"] += dcut_acceptance(f.numpy(), target.numpy())
                scores.append(probability)
                labels.append(target.numpy())
            result[workload] = {**metrics(counts), **regression(scores, labels)} if scores else None
            pooled.update(counts)
            pooled_q.extend(scores)
            pooled_y.extend(labels)
    result["pooled"] = {**metrics(pooled), **regression(pooled_q, pooled_y)} if pooled_q else None
    return result


def fit(path):
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    train, test, stable_test, split, quality = [], {}, {}, {}, {}
    for workload in WORKLOADS:
        streams, stable_streams = {}, {}
        compared, agree = 0, 0
        for file in sorted((path / workload).glob("trace-*.npz")):
            key = file.stem.removeprefix("trace-")
            with np.load(file) as data:
                streams[key] = data["features"], data["labels"]
                stable = data["hf_stable"]
                stable_streams[key] = tuple(value[stable] for value in streams[key])
                compared += int(data["target_compared"])
                agree += int(data["target_agree"])
                y, positions = data["labels"], data["offsets"]
                if len(y) and (
                    positions[0] != 0 or not np.array_equal(np.diff(positions), 1 + y[:-1])
                ):
                    raise ValueError("broken full-width trajectory")
        keys = sorted(streams)
        if len(keys) != 32:
            raise ValueError(f"incomplete prompt set for {workload}")
        train_keys, test_keys = keys[::2], keys[1::2]
        split[workload] = {"train": train_keys, "test": test_keys}
        quality[workload] = {
            "target_argmax_agree": agree,
            "target_compared": compared,
            "eligible_train_prompts": sum(bool(len(streams[k][1])) for k in train_keys),
            "eligible_test_prompts": sum(bool(len(streams[k][1])) for k in test_keys),
            "stable_test_prompts": sum(bool(len(stable_streams[k][1])) for k in test_keys),
        }
        train.extend(split_rows(streams, train_keys))
        test[workload] = split_rows(streams, test_keys)
        stable_test[workload] = split_rows(stable_streams, test_keys)
    all_keys = [key for group in split.values() for keys in group.values() for key in keys]
    if len(set(all_keys)) != len(all_keys):
        raise ValueError("prompt reuse across splits or workloads")
    (path / "prompt-split.json").write_text(json.dumps(split, indent=2) + "\n")
    x, y = (torch.cat(part) for part in zip(*train, strict=True))
    assert x.shape == (len(y), FEATURES)
    mu, std = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-5)
    x = (x - mu) / std
    net = predictor()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    for _ in range(20):
        for batch in torch.randperm(len(x)).split(128):
            opt.zero_grad()
            loss(net(x[batch]), y[batch]).backward()
            opt.step()
    torch.save({"model": net.state_dict(), "mean": mu, "std": std}, path / "predictor.pt")
    result = {"seed": SEED, "training_steps": len(y), "input_quality": quality, "holdout": {}}
    net.eval()
    result["holdout"] = evaluate(net, mu, std, test)
    result["hf_stable_holdout"] = evaluate(net, mu, std, stable_test)
    with (path / "comparison.json").open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    fit(p.parse_args().path)
