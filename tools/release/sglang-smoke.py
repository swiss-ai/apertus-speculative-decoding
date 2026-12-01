#!/usr/bin/env python3
"""Exercise plain Apertus before DSpark with a small fixed greedy probe."""

import argparse
import json
import os
import shlex
import signal
import sys
import time
from contextlib import contextmanager, suppress
from pathlib import Path
from subprocess import Popen, TimeoutExpired
from urllib.error import URLError
from urllib.request import Request, urlopen

PROMPTS = (
    "A box has 12 red buttons and 7 blue buttons. How many buttons are there?",
    "Write a Python function that returns the sum of the squares of a list of integers.",
    "Complete the sequence 2, 4, 8, 16, 32 with the next three numbers.",
    "Translate 'the train arrives at noon' into German.",
)
BASE_URL = "http://127.0.0.1:18100"


def request(path, payload=None, timeout=20):
    body = json.dumps(payload).encode() if payload is not None else None
    req = Request(BASE_URL + path, data=body, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as response:
        return response.read()


@contextmanager
def server(label, argv, output):
    (output / f"{label}-command.txt").write_text(shlex.join(argv) + "\n")
    with (output / f"{label}-server.log").open("w") as log:
        process = Popen(argv, stdout=log, stderr=log, start_new_session=True)
        try:
            deadline = time.monotonic() + 420
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"{label} server exited with status {process.returncode}")
                try:
                    request("/health", timeout=2)
                except (URLError, TimeoutError):
                    time.sleep(2)
                else:
                    yield
                    return
            raise TimeoutError(f"{label} server did not become healthy after 420 seconds")
        finally:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=15)
            except TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def probe(label, mode, target, output):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(target, local_files_only=True, trust_remote_code=True)
    rows = []
    for index, prompt in enumerate(PROMPTS, start=1):
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=mode,
        )
        token_ids = tokenizer.encode(rendered, add_special_tokens=False)
        payload = {
            "input_ids": token_ids,
            "sampling_params": {"temperature": 0, "max_new_tokens": 64},
        }
        result = json.loads(request("/generate", payload))
        assert result["output_ids"], f"No tokens generated for prompt {index}"
        meta = result["meta_info"]
        rows.append(
            {
                "prompt_id": index,
                "output_ids": result["output_ids"],
                "verify_steps": meta.get("spec_verify_ct", 0),
                "accepted": meta.get("spec_num_correct_drafts", 0),
                "proposed": meta.get("spec_num_proposed_drafts", 0),
                "accept_length": meta.get("spec_accept_length"),
            }
        )
    (output / f"{label}.json").write_text(json.dumps(rows, indent=2) + "\n")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--head")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tp", required=True, type=int)
    parser.add_argument("--thinking", action="store_true")
    args = parser.parse_args()

    import sglang
    import transformers

    runtime = {
        "sglang": sglang.__version__,
        "sglang_source": sglang.__file__,
        "transformers": transformers.__version__,
        "transformers_source": transformers.__file__,
    }
    (args.output / "runtime.json").write_text(json.dumps(runtime, indent=2) + "\n")

    common = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        args.target,
        "--tp-size",
        str(args.tp),
        "--host",
        "127.0.0.1",
        "--port",
        "18100",
        "--trust-remote-code",
        "--model-impl",
        "sglang",
        "--context-length",
        "8192",
        "--attention-backend",
        "flashinfer",
        "--disable-cuda-graph",
        "--disable-radix-cache",
        "--max-running-requests",
        "4",
    ]
    with server("plain", common, args.output):
        first = probe("plain-1", args.thinking, args.target, args.output)
        repeat = probe("plain-2", args.thinking, args.target, args.output)

    stable = [a["output_ids"] == b["output_ids"] for a, b in zip(first, repeat, strict=True)]
    summary = {"plain_repeated_match": stable}
    if args.head:
        speculative = [
            "--speculative-algorithm",
            "DSPARK",
            "--speculative-draft-model-path",
            args.head,
            "--speculative-dspark-block-size",
            "3",
            "--speculative-num-draft-tokens",
            "4",
        ]
        with server("dspark", [*common, *speculative], args.output):
            draft = probe("dspark", args.thinking, args.target, args.output)
        summary.update(
            {
                "dspark_vs_plain_match": [
                    a["output_ids"] == b["output_ids"] for a, b in zip(first, draft, strict=True)
                ],
                "verify_steps": sum(row["verify_steps"] for row in draft),
                "accepted": sum(row["accepted"] for row in draft),
                "proposed": sum(row["proposed"] for row in draft),
            }
        )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if args.head and (summary["accepted"] == 0 or not all(summary["dspark_vs_plain_match"])):
        raise SystemExit("DSpark did not pass the acceptance and greedy parity checks")
    if not all(stable):
        raise SystemExit("The repeated plain controls disagreed")


if __name__ == "__main__":
    main()
