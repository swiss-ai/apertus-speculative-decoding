"""Check the sanitized export before making any paired qualification claim."""

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from inference import NAMES, accuracy, compare, pool_shards, resources, verdict
from select_lengths import freeze

from apertus_bench.stats import distribution


def read(path):
    return json.loads(path.read_text())


def jsonl(path):
    return list(map(json.loads, path.read_text().splitlines()))


HERE = Path(__file__).resolve().parent
RUNTIME = read(HERE.parent / "dspark-paired/runtime.json")


def checkpoint(name):
    if name.startswith("plain"):
        return None
    files = RUNTIME["heads"][name]["files"]
    entries = [dict(name=key, sha256=files[key]) for key in sorted(files)]
    return hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()


def verify_selection(pilot, folders, selection):
    regenerated = freeze([pilot / f"block-{i}" for i in (1, 2)])

    def portable(record):
        hashes = {str(Path(*Path(k).parts[-4:])): v for k, v in record["source_sha256"].items()}
        return json.loads(json.dumps({**record, "source_sha256": hashes}))

    def matches(a, b):
        # libm and Python's summation algorithm may vary across the two hosts.
        if isinstance(a, float):
            return type(b) in (float, int) and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-9)
        if type(a) is not type(b):
            return False
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(matches(v, b[k]) for k, v in a.items())
        if isinstance(a, list):
            return len(a) == len(b) and all(matches(x, y) for x, y in zip(a, b, strict=True))
        return a == b

    if not matches(portable(regenerated), portable(selection)):
        raise ValueError("selection is not reproducible from the two pilot blocks")
    revisions = set()
    for folder in folders:
        if read(folder.parent / "selection.json") != selection:
            raise ValueError("different frozen selection")
        runtime = read(folder / "runtime-verified.json")
        revisions.add(runtime["campaign_revision"])
        if runtime["checkpoint_sha256"] != {name: checkpoint(name) for name in RUNTIME["heads"]}:
            raise ValueError("runtime checkpoint mismatch")
    if len(revisions) != 1:
        raise ValueError("measurement revisions differ")


def validate(cell, load, arm, stage, signature):
    read(cell / "complete.json")
    meta = read(cell / "metadata.json")
    launch = read(cell.parent / "launch.json")
    runtime = read(cell.parents[2] / "runtime-verified.json")
    if (
        meta["stage"] != stage
        or meta["concurrency"] != load
        or meta["enable_thinking"] is not False
        or meta["temperature"] != (0 if stage == "confirm" else 0.001)
        or meta["effective_temperature"] != (0 if stage == "confirm" else 0.01)
        or f"{meta['arm']}-k{meta['k']}" != arm
        or meta["target_tensor_parallel_size"] != 1
        or launch["gpu"] != meta["gpu"]
        or launch["k"] != meta["k"]
        or launch["arm"] != ("plain" if not meta["k"] else meta["arm"])
        or meta["checkpoint_sha256"] != checkpoint(meta["arm"])
        or meta["target_revision"] != RUNTIME["target_revision"]
        or meta["container_sha256"] != RUNTIME["image_sha256"]
        or any(meta[k] != runtime[k] for k in ("node", "slurm_job_id", "campaign_revision"))
        or launch["deployment_id"] != meta["deployment_id"]
        or not read(cell.parent / "teardown.json")["passed"]
    ):
        raise ValueError(f"invalid deployment: {cell}")
    signature.add(
        tuple(
            meta[k]
            for k in (
                "corpus_sha256",
                "target_revision",
                "container_sha256",
                "campaign_revision",
                "slurm_job_id",
                "node",
            )
        )
    )
    return meta


def transport_stats(requests):
    serves = [r for r in requests if r["kind"] == "serve"]
    success = [r for r in serves if r["status"] == 200 and "error" not in r]
    complete = all(
        type(count) is int and count >= 0
        for r in serves
        if r["status"] == 200
        for count in (r.get("completion_tokens"), r.get("prompt_tokens"))
    )
    return len(success) / len(serves), complete


def diagnostics(rows, requests):
    serves = [r for r in requests if r["kind"] == "serve"]
    calls = [r for r in rows if "required" in r]
    if len(calls) != 2501 or {r["id"] for r in serves} != {r["id"] for r in rows}:
        raise ValueError("missing official requests")
    transport, complete = transport_stats(requests)
    matching = [r for r in calls if r["function_ok"]]
    multi = [r for r in requests if r["id"].startswith("multi_turn_")]
    return dict(
        requests=len(serves),
        transport=transport,
        complete_usage=complete,
        reliable=transport >= 0.99 and complete,
        http_errors=Counter(str(r["status"]) for r in serves if r["status"] != 200),
        timeouts=sum("timeout" in r.get("error", "").lower() for r in serves),
        malformed=sum(r.get("malformed", 0) for r in serves),
        unparsed_marker=sum(r.get("unparsed_marker", False) for r in serves),
        empty_call_finishes=sum(
            r.get("finish") == "tool_calls" and not r.get("calls") for r in serves
        ),
        truncated=sum(r.get("finish") == "length" for r in serves),
        reasoning=sum(r.get("reasoning", False) for r in serves),
        missed=sum(r["missing"] for r in calls),
        function_accuracy=statistics.mean(int(r["function_ok"]) for r in calls),
        full_call_set_accuracy=statistics.mean(int(r["argument_ok"]) for r in calls),
        argument_accuracy=(
            statistics.mean(int(r["argument_ok"]) for r in matching) if matching else None
        ),
        errors=Counter(str(r["error_type"] or "other") for r in rows if not r["correct"]),
        multi_turn={
            kind: distribution(1000 * r["seconds"] for r in multi if r["kind"] == kind)
            for kind in ("setup", "serve", "tool")
        },
    )


def evaluate_official(folder, load):
    official = {}
    outcomes = {}
    signatures = set()
    gpu_lanes = {}
    for name in NAMES:
        merged = folder / "merged" / name / f"c{load}"
        read(merged / "complete.json")
        outcomes[name] = read(merged / "outcomes.json")
        summary = read(merged / "summary.json")
        diag = diagnostics(outcomes[name], jsonl(merged / "requests.jsonl"))
        lane_metrics = []
        for i in range(1, 5):
            cell = folder / f"block-{i}/b{i}-{name}/c{load}"
            meta = validate(cell, load, name, "official", signatures)
            gpu = meta["gpu"]["uuid"]
            if gpu_lanes.setdefault(i, gpu) != gpu:
                raise ValueError("changed official GPU")
            transport, complete = transport_stats(jsonl(cell / "requests.jsonl"))
            diag["reliable"] &= transport >= 0.99 and complete
            lane_metrics.append({**read(cell / "metrics.json"), **read(cell / "complete.json")})
        diag["resources"] = resources(lane_metrics)
        diag["reliable"] &= all(r["counters_ok"] for r in lane_metrics)
        official[name] = dict(**summary, diagnostics=diag)
    if len(signatures) != 1 or len(set(gpu_lanes.values())) != 4:
        raise ValueError("unpaired official deployments")
    boot = accuracy(outcomes)
    for name in NAMES:
        if abs(boot["scores"][name] - official[name]["overall"]) > 0.000051:
            raise ValueError("bootstrap weights disagree with the official CSV")
        plain = {r["id"]: r["correct"] for r in outcomes[NAMES[0]]}
        official[name]["versus_plain"] = Counter(
            f"{int(plain[r['id']])}->{int(r['correct'])}" for r in outcomes[name]
        )
    return dict(arms=official, accuracy=boot)


def read_block(folder, load):
    complete = read(folder / "complete.json")
    repeat = complete["repeat"]
    by_arm = {}
    signatures = set()
    lane_keys = {}
    lane_gpus = {}
    for name in NAMES:
        rows = []
        stats = []
        gates = []
        for lane in range(1, 5):
            path = folder / f"block-{lane}"
            read(path / "complete.json")
            cell = path / f"b{lane}-{name}/c{load}"
            meta = validate(cell, load, name, "confirm", signatures)
            part = jsonl(cell / "outcomes.jsonl")
            ids = [r["id"] for r in part]
            gpu = meta["gpu"]["uuid"]
            if (
                lane_keys.setdefault(lane, ids) != ids
                or lane_gpus.setdefault(lane, gpu) != gpu
                or meta["block"] != repeat
                or meta["partition"] != lane
            ):
                raise ValueError(f"invalid GPU or prompt pairing at {cell}")
            rows.extend(part)
            stats.append({**read(cell / "summary.json"), **read(cell / "complete.json")})
            if meta["k"]:
                (gate,) = [
                    r
                    for r in read(path / "correctness.json")["gates"]
                    if r["mode"] == str(load) and r["arm"] == meta["arm"] and r["k"] == meta["k"]
                ]
                if gate["deployment_id"] != meta["deployment_id"]:
                    raise ValueError("wrong greedy control")
                gates.append(gate["passed"])
        by_arm[name] = dict(**pool_shards(rows, stats), greedy=all(gates))
    if len(signatures) != 1 or len(set(lane_gpus.values())) != 4:
        raise ValueError("unpaired confirmation block")
    return repeat, signatures.pop(), by_arm


def analyze(folders, official, selection, pilot):
    if len(folders) != 8:
        raise ValueError("need eight allocations")
    verify_selection(pilot, [*folders, official], selection)
    selected = [f"{name}-k{selection['selected'][name]['k']}" for name in ("think-on", "think-off")]
    on, off = selected
    result = {}
    passes = {name: True for name in selected}
    failures = []
    uncertain = []
    for load in (1, 32):
        data = sorted(read_block(folder, load) for folder in folders)
        if (
            [r[0] for r in data] != list(range(1, 9))
            or len({r[1][4] for r in data}) != 8
            or len({r[1][:4] for r in data}) != 1
        ):
            raise ValueError("need independent allocations on a single revision")
        blocks = [r[2] for r in data]
        evaluation = evaluate_official(official, load)
        controls = NAMES[:2]
        pairs = {(a, b) for a in NAMES[2:] for b in controls}
        pairs.update([(off, on), (on, off), (NAMES[4], NAMES[2]), (NAMES[5], NAMES[3])])
        comparisons = {f"{a}/{b}": compare(blocks, a, b) for a, b in sorted(pairs)}
        gates = {}
        for name, other in [(on, off), (off, on)]:
            refs = (*controls, other)
            gate = dict(
                accuracy=all(
                    evaluation["accuracy"]["comparisons"][name][b]["passes"] for b in refs
                ),
                tail=all(comparisons[f"{name}/{b}"]["tail_pass"] for b in refs),
                greedy=all(block[name]["greedy"] for block in blocks),
                reliable=all(
                    evaluation["arms"][a]["diagnostics"]["reliable"]
                    and all(block[a]["reliable"] for block in blocks)
                    for a in (*controls, name, other)
                ),
            )
            passes[name] &= all(gate.values())
            gates[name] = gate
        for a in NAMES[2:]:
            if not all(block[a]["greedy"] for block in blocks):
                failures.append([load, a, "greedy"])
            refs = (*controls, off if a == on else on) if a in selected else controls
            for b in refs:
                delta = evaluation["accuracy"]["comparisons"][a][b]
                if delta["upper"] <= -0.02:
                    failures.append([load, a, b, "accuracy"])
                elif not delta["passes"]:
                    uncertain.append([load, a, b, "accuracy"])
        result[str(load)] = dict(
            official=evaluation, blocks=blocks, comparisons=comparisons, gates=gates
        )
    primary = result["32"]["comparisons"][f"{off}/{on}"]
    return dict(
        loads=result,
        selected=selected,
        primary=primary,
        failures=failures,
        uncertain=uncertain,
        verdict=verdict(primary, passes[on], passes[off], not failures),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    parser.add_argument("selection", type=Path)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("official", type=Path)
    parser.add_argument("confirm", nargs=8, type=Path)
    args = parser.parse_args()
    result = analyze(args.confirm, args.official, read(args.selection), args.pilot)
    with args.dest.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
