#!/usr/bin/env python3
"""Record checkpoint progress and validate resume after every chain link.

Runs on the batch node with Python 3.6; no torch imports or checkpoint loads.
The deployment directory holds immutable copies of the small run artifacts.
"""
import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

from summarize_train import summarize


def latest_state(run):
    states = [p for p in (run / "checkpoints").glob("*/training_state.json")
              if p.parent.name.isdigit()]
    if not states:
        return None, {"global_step": 0}
    path = max(states, key=lambda p: int(p.parent.name))
    return path.parent, json.loads(path.read_text())


def audit(work, run_id, job_id, phase, return_code=0, completion_skip=False):
    run = work / "runs" / run_id
    deployment = run / "deployments" / job_id
    checkpoint, state = latest_state(run)
    plan = None
    if os.environ.get("DSPARK_TEN_EPOCH") == "1":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train/thinking-on"))
        from epoch_results import finish_final_validation, pinned_schedule, start_final_validation

        plan = pinned_schedule()
    if phase == "start":
        if plan and state.get("global_step", 0) > plan["total_updates"]:
            raise ValueError("checkpoint exceeds the full training horizon")
        if plan and state.get("global_step") == plan["total_updates"]:
            start_final_validation(run / "checkpoints", deployment, plan)
        (deployment / "initial-training-state.json").write_text(json.dumps(state))
        return 0
    initial = json.loads((deployment / "initial-training-state.json").read_text())
    report = summarize(work, run_id, job_id)
    logs = [Path(a["log"]).read_text(errors="replace") for a in report["attempts"]]
    content = "\n".join(logs)
    start_step = initial.get("global_step", 0)
    end_step = state.get("global_step", 0)
    completed = None
    if os.environ.get("BEVERIN_SINGLE_EPOCH", "0") == "1":
        from single_epoch import read_completion
        completed = read_completion(run / "checkpoints", int(os.environ["BEVERIN_EXPECTED_EPOCH_STEPS"]))
    validation_only = bool(completed and initial.get("local_step") == 0
                           and start_step == end_step and "BEVERIN_VALIDATION_ONLY" in content)
    errors = []
    if plan and end_step > plan["total_updates"]:
        errors.append("checkpoint exceeds the full training horizon")
    if plan and start_step == plan["total_updates"] and not return_code and not completion_skip:
        try:
            if (state != initial or len(report["attempts"]) != 1
                    or report["attempts"][0]["checkpoint_saved"] or report["attempts"][0]["steps"]):
                raise ValueError("unexpected activity during validation-only recovery")
            result = finish_final_validation(
                run / "checkpoints", deployment, plan, initial, content
            )
            (deployment / "ten-epoch-complete.json").write_text(json.dumps(result, indent=2))
            validation_only = True
        except (OSError, KeyError, ValueError, TypeError) as exc:
            errors.append("final validation evidence failed: " + str(exc))
    authenticated_skip = bool(completion_skip and completed)
    allow_unchanged = validation_only or authenticated_skip
    if return_code:
        errors.append("srun return code {}".format(return_code))
    if completion_skip and not authenticated_skip:
        errors.append("completion skip lacks authenticated final validation")
    if end_step <= start_step and not allow_unchanged:
        errors.append("checkpoint global_step did not advance")
    if not any(a["checkpoint_saved"] for a in report["attempts"]) and not allow_unchanged:
        errors.append("no successful checkpoint save in the trainer log")
    if start_step and not authenticated_skip:
        # multi_epoch.py logs the resume it corrects (epochs after the first).
        multi = [json.loads(line.split(" ", 1)[1]) for line in content.splitlines()
                 if line.startswith("BEVERIN_MULTI_EPOCH_RESUME ")]
        if any(int(m.get("global_step", -1)) == start_step for m in multi):
            resumed = True
        elif initial.get("local_step", 0):
            resumed = any(int(n) == start_step for n in re.findall(
                r"Resuming mid-epoch from.*?global_step=(\d+)", content, re.DOTALL
            ))
        else:
            resumed = "Resuming training on epoch" in content
        if not resumed:
            errors.append("expected checkpoint resume was not logged")
    if checkpoint:
        for name in ("model.safetensors", "optimizer_state_dict.pt",
                     "scheduler_state_dict.pt", "training_state.json"):
            if not (checkpoint / name).is_file() or not (checkpoint / name).stat().st_size:
                errors.append("missing or empty checkpoint artifact: " + name)
        marker_path = checkpoint / "verified-finite.json"
        try:
            marker = json.loads(marker_path.read_text())
        except (OSError, ValueError):
            marker = None
        if (not isinstance(marker, dict) or marker.get("finite") is not True
                or int(marker.get("global_step", -1)) != int(state.get("global_step", -2))):
            errors.append("checkpoint lacks a matching verified-finite marker")
        shutil.copy2(str(checkpoint / "training_state.json"),
                     str(deployment / "final-training-state.json"))
    for name in ("train_command.txt", "speculators.patch", "run.yaml", "rollback-ledger.json"):
        source = run / "checkpoints" / name
        if source.is_file():
            shutil.copy2(str(source), str(deployment / name))
    for source, name in ((run / "checkpoints" / "single-epoch-complete.json", "single-epoch-complete.json"),
                         (checkpoint / "val_metrics.json" if checkpoint else deployment / "missing", "val_metrics.json"),
                         (checkpoint / "config.json" if checkpoint else deployment / "missing", "checkpoint-config.json")):
        if source.is_file():
            shutil.copy2(str(source), str(deployment / name))
    report.update({
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "initial_state": initial, "final_state": state,
        "return_code": return_code, "status": "needs_attention" if errors else "ok",
        "validation_only": validation_only, "completion_skip": authenticated_skip,
        "single_epoch_complete": bool(completed),
        "errors": errors,
    })
    (deployment / "job-audit.json").write_text(json.dumps(report, indent=2))
    print("BEVERIN_AUDIT " + json.dumps({
        "job_id": job_id, "initial_step": start_step, "final_step": end_step,
        "status": report["status"], "errors": errors,
    }))
    return int(bool(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("start", "finish"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--return-code", type=int, default=0)
    parser.add_argument("--completion-skip", action="store_true")
    args = parser.parse_args()
    raise SystemExit(audit(args.work, args.run_id, args.job_id, args.phase, args.return_code,
                          args.completion_skip))
