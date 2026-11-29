"""Sample each engine's exported scheduler gauges on the benchmark client's clock."""

import json
import sys
import time
import urllib.request

from prometheus_client.parser import text_string_to_metric_families

GAUGES = {
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:kv_cache_usage_perc",
    "vllm:num_preemptions_total",
}


def engine_counts(record, name):
    return {
        int(labels["engine"]): value
        for metric, labels, value in record.get("gauges", [])
        if metric == f"vllm:num_requests_{name}"
    }


def sample():
    timestamp = time.perf_counter()
    with urllib.request.urlopen("http://127.0.0.1:8000/metrics", timeout=2) as response:
        body = response.read().decode()
    values = [
        [s.name, s.labels, s.value]
        for family in text_string_to_metric_families(body)
        for s in family.samples
        if s.name in GAUGES
    ]
    return {"start": timestamp, "end": time.perf_counter(), "gauges": values}


if __name__ == "__main__":
    with open(sys.argv[1], "x", buffering=1) as f:
        while True:
            try:
                record = sample()
            except OSError as error:
                record = {"time": time.perf_counter(), "error": str(error)}
            f.write(json.dumps(record, allow_nan=False) + "\n")
            time.sleep(1)
