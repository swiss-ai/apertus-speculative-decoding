"""Persist Slurm handoffs for one role. Works with Python 3.6 on the Beverin login node."""

import argparse
import datetime
import fcntl
import json
import os
import re
import secrets
import shlex
import shutil
import subprocess
import time
from pathlib import Path

import handoff_control
from pilot_gate import admit
from slurm_receipts import receipt_ids
from smoke_binding import verify as verify_smoke
from teacher_cohorts import expected_part_runtime, file_hash, load
from teacher_lease import TERMINAL, part_claims, plan_paths
from teacher_worker import restore_publication
from training_recovery import inspect_run


def atomic(path, obj):
    temporary = path.with_suffix(f".pending-{os.getpid()}")
    temporary.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    os.replace(str(temporary), str(path))


class ReapedFailure(RuntimeError):
    def __init__(self, argv, result):
        super().__init__(f"{argv[0]}: {result.stdout.strip()[-1100:]}")
        self.returncode = result.returncode


def command(argv, env=None):
    result = subprocess.run(
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,  # noqa: UP021 - Python 3.6 login nodes
        env=env,
    )
    if result.returncode:
        raise ReapedFailure(argv, result)
    return result.stdout


class Driver:
    def __init__(self, args):
        self.args = args
        self.data = args.campaign
        self.root = Path(__file__).resolve().parents[4]
        self.scripts = self.root / "methods/dspark/train/thinking-on"
        self.control = self.data / "control"
        self.control.mkdir(exist_ok=True)
        self.state_path = self.control / (args.role + ".json")
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
        self.history = self.state.setdefault("history", {})
        self.intents = self.state.setdefault("intents", {})
        self.state["control_source"] = str(self.root)

    def save(self):
        atomic(self.state_path, self.state)

    def active(self, name):
        raw = command(["squeue", "--me", "-h", "-n", name, "-o", "%i"])
        return sorted(set(line.strip().split("_")[0] for line in raw.splitlines() if line.strip()))

    def finished(self, ident):
        raw = command(["sacct", "-nPX", "-j", str(ident), "-o", "State%32"])
        states = {line.strip().split()[0].rstrip("+|") for line in raw.splitlines() if line.strip()}
        if not states or not states <= TERMINAL:
            return None
        # Requeued/preempted allocations can reappear in squeue before sacct is updated.
        queued = command(["squeue", "--me", "-h", "-o", "%F"])
        if str(ident) in set(queued.split()):
            return None
        return sorted(states)

    def reconcile(self, key):
        intent = self.intents[key]
        if "tag" not in intent:
            return "attention: legacy unconfirmed submission " + key
        folder = self.control / "submissions" / intent["tag"]
        if json.loads((folder / "intent.json").read_text()) != intent:
            raise ValueError("immutable submission intent disagrees with controller ledger")
        error = folder / "launcher-error.json"
        if not (folder / "sbatch-argv.json").exists() and error.exists():
            failure = json.loads(error.read_text())
            if failure.get("reaped") is True and failure.get("returncode"):
                # The wrapper durably records argv before spawning real sbatch.
                self.state.setdefault("pre_submit_failures", {}).setdefault(key, []).append(
                    {"tag": intent["tag"], "time": failure["time"], "error": failure["error"]}
                )
                self.intents.pop(key)
                self.save()
                return "pre-submit failure {}: {}".format(intent["tag"], failure["error"])
        ids, rejection = receipt_ids(intent, folder, command)
        if len(ids) > 1:
            raise ValueError("multiple Slurm job IDs claim the same submission")
        if not ids and not rejection:
            return "reconciling unconfirmed submission " + intent["tag"]
        if ids:
            ident = ids.pop()
            self.history.setdefault(key, []).append(
                {
                    "id": ident,
                    "tag": intent["tag"],
                    "issued": intent["time"],
                    "recovery": intent.get("environment", {}).get("RECOVERY_REASON"),
                }
            )
            status = f"submitted {key} {ident}"
        else:
            status = "quota: " + intent["name"]
        self.intents.pop(key)
        self.save()
        return status

    def submit(self, key, name, argv, env):
        past = self.history.setdefault(key, [])
        if key in self.intents:
            return self.reconcile(key)
        failures = self.state.get("pre_submit_failures", {}).get(key, [])
        if len(failures) >= 3:
            return "attention: three proven pre-submit failures for " + key
        if failures and time.time() < failures[-1]["time"] + 120:
            return "waiting to retry proven pre-submit failure for " + key
        if past:
            terminal = self.finished(past[-1]["id"])
            if terminal is None:
                return "waiting for accounting " + past[-1]["id"]
            if len(past) >= 3:
                return "attention: three attempts without the required receipt for " + key
        if not key.startswith("parts:") and self.active(name):
            return "waiting for active job named " + name
        tag = f"opb70-{self.args.role}-{secrets.token_hex(12)}"
        folder = self.control / "submissions" / tag
        folder.mkdir(parents=True)
        intent = {
            "tag": tag,
            "name": name,
            "time": time.time(),
            "argv": list(map(str, argv)),
            "environment": env,
        }
        atomic(folder / "intent.json", intent)
        self.intents[key] = intent
        self.save()
        real = shutil.which("sbatch")
        if not real:
            raise ValueError("missing Slurm sbatch executable")
        launch_env = dict(os.environ, **env)
        launch_env.update(
            PATH=str(self.scripts / "scheduler-bin") + os.pathsep + launch_env["PATH"],
            DSPARK_SUBMIT_TAG=tag,
            DSPARK_SUBMIT_DIR=str(folder),
            DSPARK_REAL_SBATCH=real,
        )
        try:
            command(intent["argv"], launch_env)
        except ReapedFailure as exc:
            atomic(
                folder / "launcher-error.json",
                {
                    "error": str(exc),
                    "time": time.time(),
                    "reaped": True,
                    "returncode": exc.returncode,
                },
            )
        return self.reconcile(key)

    def part_progress(self):
        receipts = sorted((self.data / "parts").glob("part-*/READY.json"))
        if len(receipts) == self.state.get("parts_sealed", -1):
            return
        self.state["parts_sealed"] = len(receipts)
        if not receipts:
            return
        done = [json.loads(p.read_text()) for p in receipts]
        rows = sum(r["rows"] for r in done)
        conversations = sum(r["conversations"] for r in done)
        total_tokens = sum(r["completion_tokens"] for r in done)
        progress = {
            "sealed_parts": len(done),
            "sealed_conversations": conversations,
            "generated_turns": rows,
            "generated_completion_tokens": total_tokens,
            "inner_prefix_turns": sum(r.get("with_inner_prefix", 0) for r in done),
            "inner_suffix_turns": sum(r.get("with_inner_suffix", 0) for r in done),
            "incomplete_ancestor_turns": sum(r.get("unclean_ancestor_turns", 0) for r in done),
            "source_turns_without_generation": sum(r["accounted_turns"] - r["rows"] for r in done),
        }
        cohorts = {}
        for index, path in enumerate(receipts):
            ready = done[index]
            cluster, _ = expected_part_runtime(
                self.data, int(path.parent.name.split("-")[1]), ready
            )
            cohorts.setdefault(cluster, []).append(ready)
        progress["by_teacher_cluster"] = {}
        for cluster, items in cohorts.items():
            hardware = "GH200" if cluster == "clariden" else "MI300A"
            uninterrupted = [r for r in items if r["previously_done"] == 0]
            summary = {
                "parts": len(items),
                "conversations": sum(r["conversations"] for r in items),
                "completion_tokens": sum(r["completion_tokens"] for r in items),
                "accelerator": hardware,
            }
            if uninterrupted:
                rate = sum(r["completion_tokens"] for r in uninterrupted) / sum(
                    r["generation_seconds_this_attempt"] for r in uninterrupted
                )
                hours = (1358781 - conversations) * total_tokens / conversations / rate * 4 / 3600
                summary.update(
                    completion_tokens_per_node_second_uninterrupted_shards=rate,
                    remaining_accelerator_hours_if_all_on_this_cluster_excluding_startup=hours,
                )
                if len(cohorts) == 1 and cluster == "clariden":
                    progress["completion_tokens_per_node_second_uninterrupted_shards"] = rate
                    progress["projected_remaining_generation_gh200_hours_excluding_startup"] = hours
            progress["by_teacher_cluster"][cluster] = summary
        atomic(self.control / "full-shard-progress.json", progress)

    def generation_candidates(self, missing):
        # A renamed split still belongs to its submitted array. Missing queue AND accounting
        # evidence is ambiguous, so only terminal, tagged records unlock a previously issued part.
        issued = {}
        for key, history in self.history.items():
            if key.startswith("parts:"):
                parts = set(map(int, key[6:].split(","))) & set(missing)
                if parts:
                    for row in history:
                        issued[row["id"]] = (row["tag"], parts)
        if not issued:
            return missing
        queue = command(["squeue", "--array", "--me", "-h", "-o", "%F|%K|%T|%k"])
        active = set()
        for line in queue.splitlines():
            job, idx, _, tag = line.strip().split("|", 3)
            if job in issued and idx.isdigit() and int(idx) in issued[job][1]:
                if tag != issued[job][0]:
                    raise ValueError("active generation array has a different submission tag")
                active.add(int(idx))
        unresolved = {
            (job, idx) for job, (_, parts) in issued.items() for idx in parts if idx not in active
        }
        if unresolved:
            ids = ",".join(sorted({job for job, _ in unresolved}))
            rows = command(
                ["sacct", "-nPX", "-j", ids, "-o", "JobID,State%32,Comment%80,SubmitLine%8000"]
            )
            for line in rows.splitlines():
                fields = line.split("|", 3)
                if len(fields) != 4:
                    continue
                ident, state, tag, submission = (field.strip() for field in fields)
                job, _, ix = ident.partition("_")
                if not ix.isdigit() or (job, int(ix)) not in unresolved:
                    continue
                if state.split(" ", 1)[0] not in TERMINAL:
                    continue
                expected_tag = issued[job][0]
                if not tag:
                    # Slurm can retain SubmitLine after dropping the job comment.
                    try:
                        if "--comment=" + expected_tag in shlex.split(submission):
                            tag = expected_tag
                    except ValueError:
                        continue
                if tag == expected_tag:
                    unresolved.discard((job, int(ix)))
        reserved = active | {idx for _, idx in unresolved}
        return [idx for idx in missing if idx not in reserved]

    def recover_published(self, damaged):
        root = self.data / "teacher-handoff"
        published, blocked = set(), set()
        for cert in (root / "published").glob("part-*.json"):
            part = int(cert.stem.split("-")[1])
            published.add(part)
            ready = self.data / "parts" / cert.stem / "READY.json"
            issue = self.control / "repair-needed" / cert.name
            reported = damaged.exists() and load(damaged)["part"] == cert.stem
            if (
                not (reported or issue.exists())
                and ready.exists()
                and file_hash(ready) == load(cert)["ready_sha256"]
            ):
                continue
            try:
                restore_publication(self.data, part)
            except BlockingIOError:
                blocked.add(part)
                continue
            except (OSError, ValueError, KeyError) as exc:
                blocked.add(part)
                issue.parent.mkdir(exist_ok=True)
                atomic(
                    issue,
                    {
                        "part": part,
                        "certificate_sha256": file_hash(cert),
                        "policy": "preserve the published Beverin cohort; operator repair required",
                        "error": str(exc),
                    },
                )
                continue
            for report in ([damaged] if reported else []) + ([issue] if issue.exists() else []):
                previous = self.data / "recovery" / (cert.stem + "-beverin")
                previous.mkdir(parents=True, exist_ok=True)
                report.rename(previous / ("verified-repair-" + file_hash(report) + ".json"))
        return published, blocked

    def native(self):
        for key in list(self.intents):
            status = self.reconcile(key)
            if key.startswith("parts:") and status.startswith("quota:"):
                self.state["chunk_size"] = max(1, len(key[6:].split(",")) // 2)
            return status
        generation = self.args.generation
        revision = generation.name
        script = generation / "methods/dspark/train/thinking-on/submit.sh"
        env = {"DATA": str(self.data), "REPO_ROOT": str(generation), "REVISION": revision}
        pilot = self.data / "pilots" / revision / "READY.json"
        if not pilot.exists():
            self.history.setdefault("pilot", [{"id": self.args.pilot, "adopted": True}])
            return self.submit(
                "pilot", "opb70b-on-pilot", ["bash", script], dict(env, MODE="pilot")
            )
        allowed = {self.args.pilot} | {
            r["id"] for r in self.history.get("pilot", []) if r.get("tag")
        }
        # Recheck each controller process and before a new allocation, including cache hits.
        cache = self.control / "pilot-admitted.json"
        if not getattr(self, "_pilot_verified", False):
            current = admit(self.data, generation, revision, allowed)
            if cache.exists() and json.loads(cache.read_text()) != current:
                raise ValueError("cached pilot admission does not match the live inputs")
            if not cache.exists():
                atomic(cache, current)
            self._pilot_verified = True
        if plan_paths(self.data):
            status = handoff_control.clariden(self)
            self.state["teacher_handoff"] = status or "checking approved destination slots"
        if (self.data / "matched/comparison.json").exists():
            if part_claims(self.data):
                return "matched corpus complete; waiting to return remaining source array tasks"
            return "complete"
        if self.active("opb70b-match"):
            return "assembling and checking complete training corpus"
        corrupt = self.control / "damaged-output.json"
        published, blocked = self.recover_published(corrupt)
        if corrupt.exists() and int(load(corrupt)["part"].split("-")[1]) not in published:
            info = json.loads(corrupt.read_text())
            stem = info["part"]
            if not re.fullmatch(r"part-\d{3}", stem):
                raise ValueError("invalid damaged output identifier")
            backup = self.data / "recovery" / ("{}-{}".format(stem, info["job"]))
            folder = self.data / "parts" / stem
            backup.parent.mkdir(exist_ok=True)
            if not backup.exists() and folder.exists():
                folder.rename(backup)
            if (self.data / "coverage.json").exists():
                (self.data / "coverage.json").rename(backup / "prior-coverage.json")
            corrupt.rename(backup / "damaged-output.json")
        if not blocked:
            self.part_progress()
        missing = [
            i
            for i in range(256)
            if not (self.data / "parts" / (f"part-{i:03d}") / "READY.json").exists()
        ]
        if not missing and not blocked:
            return self.submit(
                "assemble",
                "opb70b-match",
                ["bash", self.scripts / "campaign.sh"],
                {"MODE": "assemble", "CAMPAIGN": str(self.data)},
            )
        reserved = part_claims(self.data)
        missing = self.generation_candidates(
            [i for i in missing if i not in reserved and i not in published]
        )
        if not missing:
            if blocked:
                return "attention: published Beverin parts require verified recovery: " + str(
                    sorted(blocked)
                )
            return "full generation active or awaiting tagged accounting"
        current = admit(self.data, generation, revision, allowed)
        if current != load(cache):
            raise ValueError("cached pilot admission changed before generation retry")
        chunk = missing[: self.state.get("chunk_size", 256)]
        indices = ",".join(str(i) for i in chunk)
        # Repaired parts and new subsets get their own bounded retry history.
        key = "parts:" + indices
        status = self.submit(
            key,
            "opb70b-on-parts",
            ["bash", script],
            dict(env, MODE="parts", PARTS=indices, NODES="8"),
        )
        if status.startswith("quota:") and len(chunk) > 1:
            self.state["chunk_size"] = max(1, len(chunk) // 2)
            self.save()
        return status

    def training(self, arm, report):
        root = self.data / "training/runs" / ("opb70b-dec04-" + arm)
        final = self.data / "heads" / arm / "training-receipt.json"
        if final.exists():
            receipt = json.loads(final.read_text())
            if receipt["arm"] != arm or receipt["epochs_completed"] != 1:
                raise ValueError("invalid published receipt for " + arm)
            return "complete"
        env = {"ARM": arm, "CAMPAIGN": str(self.data)}
        script = ["bash", self.scripts / "campaign.sh"]
        name = "dspark-70b-opb70b-dec04-" + arm
        if self.active(name):
            return "training active"
        prefix = "train:" + arm + ":"
        past = sorted(
            (
                row
                for key, values in self.history.items()
                if key.startswith(prefix)
                for row in values
            ),
            key=lambda row: row["issued"],
        )
        previous = past[-1]["id"] if past else None
        interruptions = sum(
            1 for row in past if row.get("recovery") == "recoverable infrastructure interruption"
        )
        decision = inspect_run(
            root, previous, self.finished(previous) if previous else None, interruptions
        )
        decisions = self.control / "training-decisions" / arm
        decisions.mkdir(parents=True, exist_ok=True)
        evidence_file = decisions / "{}-{}-{}.json".format(
            previous or "initial", decision["outcome"], decision.get("global_step", 0)
        )
        if not evidence_file.is_file() or json.loads(evidence_file.read_text()) != decision:
            atomic(evidence_file, decision)
        if decision["outcome"] in {"hold", "wait"}:
            return decision["outcome"] + ": " + decision["reason"]
        if decision["outcome"] == "scan":
            return self.submit(
                "resume-scan:{}:{}".format(arm, decision["global_step"]),
                "opb70b-scan-" + arm,
                script,
                dict(env, MODE="scan"),
            )
        if decision["outcome"] == "complete":
            final_step = int(report["expected_optimizer_steps"])
            scans = []
            for p in root.glob("deployments/*/finiteness-scan.json"):
                item = json.loads(p.read_text())
                if item.get("verified_finite_marker", {}).get("global_step") == final_step:
                    if not item["finite"]:
                        return "attention: final finiteness scan failed"
                    scans.append(p)
            if not scans:
                return self.submit(
                    "scan:" + arm, "opb70b-scan-" + arm, script, dict(env, MODE="scan")
                )
            return self.submit(
                "export:" + arm, "opb70b-export-" + arm, script, dict(env, MODE="export")
            )
        smoke_hash = verify_smoke(self.args.runtime_smoke, self.root)
        env.update(
            MODE="train",
            CHAIN="1",
            RUNTIME_SMOKE=str(self.args.runtime_smoke),
            RUNTIME_SMOKE_SHA256=smoke_hash,
            RECOVERY_REASON=decision["reason"],
        )
        return self.submit("{}{}".format(prefix, decision.get("global_step", 0)), name, script, env)

    def beverin(self):
        for key in list(self.intents):
            return self.reconcile(key)
        if (self.data / "teacher-handoff/batches").exists():
            status = handoff_control.beverin(self)
            self.state["teacher_handoff"] = status or "checking approved destination slots"
            if status:
                return status
        ready = self.data / "matched/comparison.json"
        if not ready.exists():
            return "waiting for complete, matched training corpus"
        report = json.loads(ready.read_text())
        budget = report["optimization"]
        if (
            min(
                budget["achieved_off_example_fraction"], budget["achieved_off_supervision_fraction"]
            )
            < 0.1
        ):
            return "attention: below 10% off-mode coverage; diagnose feasibility before training"
        smoke = self.args.runtime_smoke
        if (
            not (smoke / "result.json").exists()
            or not json.loads((smoke / "result.json").read_text())["complete"]
        ):
            return "waiting for the actual trainer integration smoke"
        states = {arm: self.training(arm, report) for arm in ("on-only", "mixed")}
        if all(v == "complete" for v in states.values()):
            if part_claims(self.data):
                return "training complete; reconciling remaining source array tasks"
            return "complete"
        return json.dumps(states, sort_keys=True)

    def run(self):
        lock = (self.control / (self.args.role + ".lock")).open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                if (self.control / "PAUSE").exists():
                    status = "paused by operator; submitted jobs remain running"
                else:
                    status = self.native() if self.args.role == "clariden" else self.beverin()
            except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                status = f"attention: {type(exc).__name__}: {str(exc)[:1100]}"
            if status != self.state.get("status"):
                print(
                    "{} {}".format(datetime.datetime.utcnow().isoformat() + "Z", status), flush=True
                )
            self.state.update(status=status, pid=os.getpid(), checked_unix=int(time.time()))
            self.save()
            if self.args.once or status == "complete":
                return
            if self.args.role != "clariden":
                time.sleep(120)
                continue
            # Wake the source controller promptly when an unassigned allocation advertises
            # capacity. An ordinary queue poll can outlive a narrow economic approval.
            handoff = self.data / "teacher-handoff"
            for _ in range(8):
                time.sleep(15)
                if any(
                    time.time() - marker.stat().st_mtime < 30
                    and not (handoff / "grants" / marker.name).exists()
                    for marker in (handoff / "workers").glob("*.json")
                ):
                    break


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("role", choices=("clariden", "beverin"))
    ap.add_argument("--campaign", type=Path, required=True)
    ap.add_argument("--generation", type=Path, required=True)
    ap.add_argument("--pilot", required=True)
    ap.add_argument("--runtime-smoke", type=Path, required=True)
    ap.add_argument("--once", action="store_true")
    Driver(ap.parse_args()).run()
