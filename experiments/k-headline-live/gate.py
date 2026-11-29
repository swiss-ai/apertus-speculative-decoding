"""Gate one live window from inside the client pod, straight against the Service.

  python3 gate.py --model ID --speculative {yes,no}

Checks that /v1/models lists exactly the expected model, that one short greedy
request succeeds, and that the drafter counters advance (DSpark) or are absent
(plain). Prints a JSON record; exits 1 if any check fails. Stdlib only.
"""

import argparse
import json
import re
import sys
import urllib.request

SERVICE = "http://vllm-apertus-v1p5-8b-dspark-e10.rob-poc.svc:8080"


def get(path: str) -> str:
    with urllib.request.urlopen(SERVICE + path, timeout=30) as response:
        return response.read().decode()


def draft_tokens(metrics: str) -> float | None:
    pattern = r"^vllm:spec_decode_num_draft_tokens_total\{[^}]*\} (\S+)$"
    values = [float(m.group(1)) for m in re.finditer(pattern, metrics, re.M)]
    return sum(values) if values else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--speculative", choices=("yes", "no"), required=True)
    args = parser.parse_args()
    ids = sorted(m["id"] for m in json.loads(get("/v1/models"))["data"])
    expected = sorted({args.model, args.model.removeprefix("SwissAI-Research/")})
    before = draft_tokens(get("/metrics"))
    body = json.dumps({
        "model": args.model, "max_tokens": 32, "temperature": 0,
        "messages": [{"role": "user", "content": "Count from 1 to 20, separated by commas."}],
    }).encode()  # fmt: skip
    request = urllib.request.Request(
        SERVICE + "/v1/chat/completions", body, {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        reply = json.loads(response.read())
    after = draft_tokens(get("/metrics"))
    tokens = reply["usage"]["completion_tokens"]
    if args.speculative == "yes":
        drafting = before is not None and after is not None and after > before
    else:
        drafting = after is None
    record = {
        "models": ids,
        "models_ok": ids == expected,
        "completion_tokens": tokens,
        "request_ok": tokens > 0,
        "draft_tokens_before": before,
        "draft_tokens_after": after,
        "drafter_ok": drafting,
    }
    record["ok"] = record["models_ok"] and record["request_ok"] and drafting
    print(json.dumps(record))
    return 0 if record["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
