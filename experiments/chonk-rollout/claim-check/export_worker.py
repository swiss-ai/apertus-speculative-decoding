"""Export pinned NeMo's synchronous verifier, leaving its Ray actor decorator off."""

import argparse
import ast
import hashlib
from pathlib import Path

EXPECTED = "68144f4cd4b2a462207b970a37c05d3abe8e914934389e0c662812fdb4251955"
IMPORTS = """import contextlib
import io
import logging
from typing import Any, Union
from math_verify.errors import TimeoutException
from math_verify.metric import math_metric
from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig
"""


def export(source, destination):
    if hashlib.sha256(source.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("unexpected patched NeMo math_environment.py")
    code = source.read_text()
    tree = ast.parse(code)
    selected = {node.name: node for node in tree.body if hasattr(node, "name")}
    parts = [
        IMPORTS,
        "@contextlib.contextmanager\n" + ast.get_source_segment(code, selected["_mute_output"]),
    ]
    for name in ("_select_extracted_answer", "HFVerifyWorker"):
        parts.append(ast.get_source_segment(code, selected[name]))
    with destination.open("x") as f:
        f.write("\n\n".join(parts) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.source, args.destination)
