"""Score all 25 completed Chonk cells with the archived training-recipe CPU scorer."""

from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

from matrix_inputs import add_blocks, block_roots, cli, matrix_cells, require, write
from score_claim import score_one

PACKAGES = (
    "apertus-common",
    "transformers",
    "tokenizers",
    "math-verify",
    "latex2sympy2-extended",
)


def main():
    parser = cli(__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cpus", type=int, default=6)
    add_blocks(parser)
    args = parser.parse_args()
    roots = block_roots(parser, args.block)
    tasks = list(matrix_cells(roots))
    for run, _, _, _, _ in tasks:
        require((run / "complete-time.txt").is_file(), f"incomplete allocation {run.name}")
    inputs = [(cell, args.target, run, round_number) for run, _, _, round_number, cell in tasks]
    with ProcessPoolExecutor(max_workers=args.cpus) as pool:
        cells = list(pool.map(score_one, inputs))
    for record, (_, arm, block, round_number, _) in zip(cells, tasks, strict=True):
        require(
            (record["arm"], record["cell"], record["round"]) == (arm, block, round_number),
            "grade does not identify the intended cell",
        )
    write(args.output, {"packages": {p: version(p) for p in PACKAGES}, "cells": cells})


if __name__ == "__main__":
    main()
