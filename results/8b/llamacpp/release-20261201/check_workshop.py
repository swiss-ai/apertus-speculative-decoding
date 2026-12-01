#!/usr/bin/env python3
"""Replay the six-prompt Apertus workshop greedy check without saving completions."""

import argparse
import ast
import hashlib
import json
import os
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

WORKSHOP = "4f77e81f02a104af94359ddccdd913e8ff0d6170"
ARMS = ("plain-a", "plain-b", "dspark-k3")


def workshop_prompts(workshop_dir):
    source = subprocess.check_output(
        ["git", "-C", str(workshop_dir), "show", f"{WORKSHOP}:scripts/bench_spec.sh"],
        text=True,
    )
    return ast.literal_eval(source.split("PROMPTS = ", 1)[1].split("\nurl = ", 1)[0])


def wait_for_health(opener, api, process):
    deadline = time.monotonic() + 150
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server exited with status {process.returncode}")
        try:
            with opener.open(api + "/health", timeout=1) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(1)
    raise TimeoutError("server did not become ready within 150 seconds")


def measure(opener, api, arm, index, prompt):
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "top_k": 1,
        "seed": 1,
        "max_tokens": 64,
    }
    request = urllib.request.Request(
        api + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with opener.open(request, timeout=180) as result:
        response = json.load(result)
    text = response["choices"][0]["message"]["content"]
    timings = response["timings"]
    return {
        "arm": arm,
        "prompt": index,
        "completion_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "tokens": timings["predicted_n"],
        "proposed": timings.get("draft_n", 0),
        "accepted": timings.get("draft_n_accepted", 0),
        "generation_ms": timings["predicted_ms"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workshop", type=Path, help="workshop checkout and CPU build")
    parser.add_argument("target", type=Path, help="target Q4_0 GGUF")
    parser.add_argument("draft", type=Path, help="DSpark Q4_0 GGUF")
    parser.add_argument("output", type=Path, help="new directory for logs and request records")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--default-cache", action="store_true", help="use original cache settings")
    mode.add_argument("--low-memory", action="store_true", help="try DSpark first with less RAM")
    args = parser.parse_args()

    workshop_dir = args.workshop.resolve()
    prompts = workshop_prompts(workshop_dir)
    args.output.mkdir(parents=True)
    env = os.environ | {
        "HOST": "127.0.0.1",
        "BACKEND": "cpu",
        "THREADS": "4",
        "THINKING": "0",
        "CTX": "2048",
        "MULTIMODAL": "0",
        "LOAD_MODE": "auto",
        "K": "3",
        "MODEL": str(args.target.resolve()),
        "DRAFT": str(args.draft.resolve()),
        "SPEC_TYPE": "draft-dspark",
    }
    server_flags = ["--no-warmup"]
    if not args.default_cache:
        server_flags.extend(["--no-cache-prompt", "--cache-ram", "0", "-b", "128", "-ub", "128"])
    if args.low_memory:
        env.update({"CTX": "512", "LOAD_MODE": "mmap"})
        server_flags.extend(["--no-repack", "--fit", "off", "--ctx-checkpoints", "0"])
    arms = ("dspark-k3", "plain-a", "plain-b") if args.low_memory else ARMS

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for arm in arms:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        api = f"http://127.0.0.1:{port}"
        launcher = "serve_spec.sh" if arm == "dspark-k3" else "serve.sh"
        command = [str(workshop_dir / "scripts" / launcher), "--", *server_flags]
        with (
            (args.output / f"{arm}.log").open("w") as log,
            (args.output / "requests.jsonl").open("a", buffering=1) as records,
        ):
            process = subprocess.Popen(
                command, env=env | {"PORT": str(port)}, stdout=log, stderr=subprocess.STDOUT
            )
            try:
                wait_for_health(opener, api, process)
                for index, prompt in enumerate(prompts, start=1):
                    row = measure(opener, api, arm, index, prompt)
                    records.write(json.dumps(row) + "\n")
            except Exception:
                print(f"{arm} failed with server status {process.poll()}", flush=True)
                raise
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
        print(f"{arm} completed {len(prompts)} requests", flush=True)


if __name__ == "__main__":
    main()
