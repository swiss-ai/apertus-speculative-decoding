"""Shared identities for the five-arm Chonk development matrix."""

import argparse
import json
from pathlib import Path

ARMS = ("compact-k3", "snapshot-k5", "compact-k5", "snapshot-k7", "compact-k7")
BASELINE = ARMS[0]
BLOCKS = {"round-6-r0": 6, "round-6-r1": 6, "round-0-r0": 0, "round-2-r0": 2, "round-4-r0": 4}
PAIRINGS = (
    ("snapshot-k5", "compact-k5"),
    ("snapshot-k7", "compact-k7"),
    *((BASELINE, arm) for arm in ARMS[1:]),
)
SAMPLES = 16
SEED = 20261129
REQUESTS = SAMPLES**2
QUALITY_FLOOR = -0.03
PROMPT_HASH = "0986eed2db25da5bb6465f1c51520efa6492654cace8b2841e10ff7827e8f207"
TOKENIZER_HASH = "18c0daf11c4f1c8055f497f2c271060e3dacc64c18fe5d7ac912f90ec8b6430b"


def add_blocks(parser, required=True):
    parser.add_argument(
        "--block",
        action="append",
        required=required,
        metavar="NAME=RUN",
        help="one completed allocation root per block; supply all five",
    )


def block_roots(parser, specs):
    roots = {}
    for arg in specs or ():
        name, sep, path = arg.partition("=")
        if not sep or name not in BLOCKS or name in roots or not path:
            parser.error(f"invalid or repeated block {name}")
        roots[name] = Path(path).resolve()
    if roots.keys() != BLOCKS.keys() or len(set(roots.values())) != len(BLOCKS):
        parser.error("supply all five blocks, each with a distinct allocation root")
    return {name: roots[name] for name in BLOCKS}


def matrix_cells(roots):
    for block, round_number in BLOCKS.items():
        run = roots[block]
        for arm in ARMS:
            yield run, arm, block, round_number, run / arm / block


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def cli(description):
    return argparse.ArgumentParser(description=description)
