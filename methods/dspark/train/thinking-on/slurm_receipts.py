"""Reconcile a specific submitted allocation, including Slurm array base IDs."""

import datetime
import json
import os
import re
import shlex


def base_id(raw):
    matched = re.fullmatch(r"(\d+)(?:_(?:\d+|\[[0-9,:\-%]+\]))?", raw)
    return matched.group(1) if matched else None


def receipt_ids(intent, folder, command):
    tag = intent["tag"]
    invocation = folder / "sbatch-argv.json"
    if not invocation.is_file():
        return set(), None
    args = json.loads(invocation.read_text())
    if args["tag"] != tag or args["argv"][1] != "--comment=" + tag:
        raise ValueError("submission tag and recorded invocation disagree")
    result = folder / "sbatch-result.json"
    if result.exists():
        raw = json.loads(result.read_text())
        if raw["tag"] != tag:
            raise ValueError("unexpected submission result tag")
        if raw["returncode"] == 0:
            got = re.fullmatch(r"(\d+)(?:;[^\s;]+)?", raw["stdout"].strip())
            if not got:
                raise ValueError("ambiguous accepted Slurm receipt")
            return {got.group(1)}, None
        # Only a documented controller rejection proves that no job was accepted.
        if (
            "QOSMaxSubmitJobPerUserLimit" in raw["stderr"]
            or "AssocMaxSubmitJobLimit" in raw["stderr"]
        ):
            return set(), "quota"
    since = datetime.datetime.fromtimestamp(intent["time"] - 300).strftime("%Y-%m-%dT%H:%M:%S")
    queue = command(["squeue", "--me", "-h", "-o", "%i|%k"])
    history = command(
        [
            "sacct",
            "-nPX",
            "-u",
            os.environ["USER"],
            "-S",
            since,
            "-o",
            "JobID,Comment%90,SubmitLine%8000",
        ]
    )
    found = set()
    for line in (queue + "\n" + history).splitlines():
        cols = line.split("|", 2)
        if len(cols) < 2 or not base_id(cols[0].strip()):
            continue
        exact = cols[1].strip() == tag
        if not exact and len(cols) == 3:
            try:
                exact = "--comment=" + tag in shlex.split(cols[2])
            except ValueError:
                continue
        if exact:
            found.add(base_id(cols[0].strip()))
    return found, None
