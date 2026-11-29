"""Print aggregate timing and source fingerprints for the six confirmation cells."""

import argparse
import hashlib
import json
import math
from pathlib import Path


def cell(run, arm, group):
    path = run / arm / f"round-{group}-on" / "summary.json"
    raw = path.read_bytes()
    info = json.loads(raw)
    expected = {
        "round": group,
        "mask": "on",
        "passed": True,
        "n_requests": 256,
        "n_ok": 256,
        "n_errors": 0,
        "forbidden_token_count": 0,
        "server_timed_requests": 256,
    }
    if any(info[k] != v for k, v in expected.items()):
        raise ValueError(f"Incomplete or mismatched cell: {path}")
    elapsed = info["wall_s"]
    if (
        elapsed <= 0
        or info["total_tokens"] <= 0
        or not math.isclose(elapsed, info["t_end"] - info["t_start"], abs_tol=1e-6)
        or not math.isclose(info["tokens_per_s"], info["total_tokens"] / elapsed)
    ):
        raise ValueError(f"Inconsistent elapsed time or token rate: {path}")
    return {
        **expected,
        **{k: info[k] for k in ("wall_s", "total_tokens", "tokens_per_s")},
        "summary_sha256": hashlib.sha256(raw).hexdigest(),
    }


def report(run):
    rows = []
    for group in (0, 2, 4):
        snapshot = cell(run, "snapshot", group)
        compact = cell(run, "recover", group)
        rows.append(
            {
                "group": group,
                "snapshot": snapshot,
                "compact": compact,
                "compact_wall_reduction": 1 - compact["wall_s"] / snapshot["wall_s"],
                "compact_throughput_ratio": compact["tokens_per_s"] / snapshot["tokens_per_s"],
            }
        )
    return {"run": run.name, "groups": rows}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run_directory", type=Path)
    print(json.dumps(report(cli.parse_args().run_directory), indent=2, allow_nan=False))
