"""Check the context reserved by both hidden-state extraction launchers."""

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("packs", "length", "expected"),
    [("training-packs.npz", 8192, 8193), ("training-packs.npz", 4096, 4097), ("", 16384, 8192)],
)
def test_extraction_context(packs, length, expected):
    result = subprocess.check_output(
        [
            "bash",
            "-euc",
            'source methods/dspark/train/common.sh; extraction_context; echo "$SEQ"',
        ],
        cwd=ROOT,
        env={
            "DSPARK_TRAIN_PACKS": packs,
            "SEQ": str(length),
            "REPO_ROOT": str(ROOT),
            "USER": "test",
        },
        text=True,
    )
    assert result.splitlines() == [str(expected), str(length)]
