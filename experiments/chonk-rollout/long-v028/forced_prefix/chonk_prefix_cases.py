"""Fixtures and identifiers shared by the client and the vLLM diagnostic."""

import json
import os
import re
from hashlib import sha256
from pathlib import Path

ARMS = {
    "compact-k3": 3,
    "snapshot-k5": 5,
    "compact-k5": 5,
    "snapshot-k7": 7,
    "compact-k7": 7,
}
PINNED_VLLM = "2cf0a6915ce544dc493a0990f2ea38d81601128a"
PINNED_FILES = {
    "vllm.v1.worker.gpu_worker": "5e8faf3e00649289c81c2917dd4557a80b0b351c33295d8e0c4b204a304e6552",
    "vllm.v1.worker.gpu.model_runner": (
        "fb08762e3a025fdc55ab8d2605a96a57d1fad7efae0fbb605cc4fe2973028aca"
    ),
    "vllm.v1.core.sched.scheduler": (
        "4b79ab760c3864af6838d555c01335deea3aac97c9be2be415fa0e5dab32f07e"
    ),
}
PROMPT = (
    "Continue this paragraph in plain English. The boat had been tied to the "
    "dock all morning, but when we returned after lunch it was"
)
MAX_ABS = 0.5
MAX_RMS = 0.1


def fixture_groups(depth):
    return {
        "full": [(depth, accepted) for accepted in range(depth + 1)],
        "ragged": [(1, 0), (2, 1), (depth, 1)],
    }


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open("x") as output:
        json.dump(value, output, indent=2, allow_nan=False)
        output.write("\n")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def diagnostic_root():
    return Path(os.environ["CHONK_PREFIX_CASES"]).resolve()


def request_case(request_id):
    # The pinned completion API adds cmpl- and an item index before the input
    # processor appends its random eight-character internal request suffix.
    match = re.fullmatch(r"cmpl-(chonk-prefix-[a-z0-9-]+-\d+)-[0-9a-f]{8}", request_id)
    return None if match is None else match[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)
