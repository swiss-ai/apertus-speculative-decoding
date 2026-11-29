"""Create an aggregate-only artifact from three completed static-depth Chonk deployments."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from statistics import quantiles

from verify_depth import report as verification_counts


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def p99(values):
    return quantiles(values, n=100, method="inclusive")[98]


def reduce(run):
    provenance = dict(line.split("=", 1) for line in (run / "launch.txt").read_text().splitlines())
    result = dict(
        comparison="static verification depths on masked development round 6",
        provenance=provenance,
        deployment_order=["depth-k2", "depth-k1", "depth-k3"],
        input_manifest_sha256=sha(run / "inputs.sha256"),
        resolved_image_sha256=(run / "image.sha256").read_text().split()[0],
        target_manifest_sha256=sha(run / "target.sha256"),
        drafter_manifest_sha256=sha(run / "drafter.sha256"),
        prompt_manifest_sha256=sha(run / "prompts.json"),
        pool_bytes_per_rank=17179869184,
        arms={},
    )
    request_reference = None
    for depth in (2, 1, 3):
        arm = run / f"depth-k{depth}"
        assert (arm / "complete-time.txt").is_file()
        startup = (arm / "serve.log").read_text(errors="replace")
        assert "reserved 16.0 GiB memory for KV Cache" in startup
        capacity = {
            int(x.replace(",", ""))
            for x in re.findall(r"GPU KV cache size: ([0-9,]+) tokens", startup)
        }
        assert len(capacity) == 1
        greedy = load(arm / "greedy/depth.json")
        assert greedy == verification_counts(
            arm / "greedy/before.prom", arm / "greedy/after.prom", depth
        )
        group = dict(advertised_kv_tokens_per_rank=capacity.pop(), greedy=greedy, rounds=[])
        for cell_name in ("1-on", "2-on"):
            cell = arm / cell_name
            measured = load(cell / "summary.json")
            assert measured["round"] == 6 and measured["passed"] and measured["mask"] == "on"
            assert measured["n_ok"] == measured["server_timed_requests"] == 256
            assert measured["n_errors"] == measured["forbidden_token_count"] == 0
            assert load(cell / "probes.json")["passed"]
            latency = []
            queue = []
            ttft = []
            identities = []
            tokens = 0
            with (cell / "requests.jsonl").open() as stream:
                for line in stream:
                    row = json.loads(line)
                    assert row["status"] == 200 and not row["error"] and row["forbidden_count"] == 0
                    tokens += len(row["output_ids"])
                    identities.append(
                        tuple(
                            row[k]
                            for k in ("prompt_idx", "sample", "seed", "max_tokens", "prompt_n")
                        )
                    )
                    ttft.append(row["ttft"])
                    latency.append(row["latency"])
                    queue.append(row["engine_metrics"]["queue_time_ms"] / 1000)
            assert len(set(identities)) == len(identities) == 256
            if request_reference is None:
                request_reference = sorted(identities)
            assert sorted(identities) == request_reference
            assert tokens == measured["total_tokens"]
            observed_depths = verification_counts(cell / "before.prom", cell / "after.prom", depth)
            assert observed_depths == load(cell / "depth.json")
            group["rounds"].append(
                dict(
                    cell=cell_name,
                    successful_requests=256,
                    forbidden_tokens=0,
                    positive_control_passed=True,
                    output_tokens=tokens,
                    wall_seconds=measured["wall_s"],
                    output_tokens_per_second=measured["tokens_per_s"],
                    p99_request_seconds=p99(latency),
                    p99_client_ttft_seconds=p99(ttft),
                    p99_scheduler_queue_seconds=p99(queue),
                    last_completer_ttft_seconds=measured["last"]["ttft"],
                    depth=observed_depths,
                    round_summary_sha256=sha(cell / "summary.json"),
                )
            )
        result["arms"][str(depth)] = group
    result["matched_request_identity_sha256"] = hashlib.sha256(
        json.dumps(request_reference, separators=(",", ":")).encode()
    ).hexdigest()
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    result = reduce(args.run)
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
