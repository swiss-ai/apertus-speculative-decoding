"""Exercise the launcher watchdog offline, with a simulated clock and no signalling tools."""

import shutil
import subprocess
from pathlib import Path

import pytest

LAUNCHER = Path(__file__).parents[1] / "methods/dspark/train/train-node.sh"


def monitor(tmp_path, ticks):
    source = LAUNCHER.read_text()
    start = source.index("stall_monitor() {")
    function = source[start : source.index("\n}", start) + 2]
    # Give the subshell only the tools it needs to parse logs. Stop before signals.
    for name in ("cat", "grep", "tail"):
        (tmp_path / name).symlink_to(shutil.which(name))
    script = function + r"""
set -euo pipefail
LOG=$PWD
tick=0
date() { echo "$tick"; }
sleep() {
  read -r tick event || return 1
  echo "$event" >> "$LOG/train-test-node0.log"
}
stamp() { echo "$tick $*"; exit 0; }
stall_monitor test
"""
    return subprocess.run(
        [shutil.which("bash"), "--noprofile", "--norc", "-c", script],
        env={"PATH": str(tmp_path)},
        cwd=tmp_path,
        input="".join(f"{tick} {event}\n" for tick, event in ticks),
        text=True,
        capture_output=True,
        check=True,
        timeout=10,
    ).stdout


def test_long_validation_advances_and_then_stalls(tmp_path):
    result = monitor(tmp_path, [
        (60, "Validation epoch 1/1 started"),
        (10800, "BEVERIN_VALIDATION_BATCHES=50"),
        (18000, "BEVERIN_VALIDATION_BATCHES=50"),
        (21600, "BEVERIN_VALIDATION_BATCHES=100"),
        (28800, "BEVERIN_VALIDATION_BATCHES=100"),
        (36060, "BEVERIN_VALIDATION_BATCHES=100"),
    ])
    assert result.startswith("36060 STALL:")
    assert "BEVERIN_VALIDATION_BATCHES=100" in result


@pytest.mark.parametrize(("event", "seconds"), [
    ("Validation epoch 1/1 started", 14400),
    ("Saving checkpoint", 2700),
    ("global_step=11257", 900),
])
def test_original_limits_are_preserved(tmp_path, event, seconds):
    result = monitor(tmp_path, [(60, event), (60 + seconds, event), (120 + seconds, event)])
    assert result.startswith(f"{120 + seconds} STALL:")
