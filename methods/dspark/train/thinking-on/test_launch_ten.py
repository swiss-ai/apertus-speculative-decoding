"""Render the real launcher against an isolated filesystem and a fake scheduler."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
SCRIPTS = Path("methods/dspark/train/thinking-on")
BEVERIN = Path("methods/dspark/beverin")
PLAN = Path("experiments/train-70b/dspark-thinking-on-10ep-20261219")


def fake_launcher(tmp_path):
    rev = "a" * 40
    scratch = tmp_path / "scratch"
    code = scratch / "src" / rev
    user = "faruk_zahiragic"
    store = tmp_path / "store"
    campaign = store / "speculative-decoding/dspark-opb-70b-thinking-on-dec04"
    study = campaign / "ten-epoch-dec22"
    target = store / "hf_models/models/swiss-ai/Apertus-v1.5-70B/config.json"
    data = campaign / "matched/on-only"
    spec = "trainer-7046ac63fac4eeb218dc2e92a385c7d1ec8c4e00"
    tools = tmp_path / "tools"
    for d in (
        code / SCRIPTS,
        code / BEVERIN,
        code / PLAN,
        tools,
        target.parent,
        campaign / "control",
        data,
        study,
        scratch / spec / ".git",
        scratch / "trainer-deps",
    ):
        d.mkdir(parents=True)
    for fn in ("submit-train.sh", "alps_image.sh", "env-vllm-alps.toml"):
        shutil.copy2(ROOT / BEVERIN / fn, code / BEVERIN / fn)
    shutil.copytree(ROOT / SCRIPTS / "scheduler-bin", code / SCRIPTS / "scheduler-bin")
    for name in ("schedule.json", "allocation_budget.tsv", "remaining_budget.tsv"):
        shutil.copyfile(ROOT / PLAN / name, code / PLAN / name)
    for name in ("ten_dependency.py", "epoch_order.py"):
        shutil.copyfile(ROOT / SCRIPTS / name, code / SCRIPTS / name)
    (code / "REVISION").write_text(rev)
    (code / "BRANCH").write_text("experiment/70b-thinking-ten-epoch-dec19")
    for p in (
        code / "PAYLOAD.sha256",
        target,
        campaign / "control/beverin.lock",
        data / "dataset-manifest.json",
        data.parent / "comparison.json",
    ):
        p.write_text("test")
    (code / SCRIPTS / "ten_preflight.py").write_text(
        "import os,sys\nsys.exit(int(os.getenv('REJECT',0)))\n"
    )
    for tool, command in {
        "hostname": "echo beverin-test",
        "squeue": 'echo "$QUEUE"',
        "sacct": 'if [[ "$*" == *--name=* ]]; then echo "$RECENT"; else echo "$HISTORY"; fi',
        "lfs": '[[ "$*" == "quota -p 8954 /capstor/scratch/cscs" ]] && echo "$QUOTA"',
        "scontrol": r'[[ "$*" =~ ^write\ batch_script\ (7890|7891|828188)\ -$ ]] && '
        'cat "$PARENT_SCRIPT"',
        "sbatch": 'echo "$*" >> "$CALLS"; echo 1234',
    }.items():
        script = tools / tool
        script.write_text("#!/bin/bash\n" + command + "\n")
        script.chmod(0o700)
    launcher = code / SCRIPTS / "launch-ten.sh"
    launcher.write_text(
        (ROOT / SCRIPTS / launcher.name)
        .read_text()
        .replace("/iopsstor/scratch/cscs/$USER/apertus-70b-thinking-dec04", str(scratch))
        .replace("/capstor/store/cscs/swissai/infra01", str(store))
        .replace("/usr/bin/sbatch", str(tools / "sbatch"))
    )
    calls = tmp_path / "calls"
    run_id = "opb70b-on-10ep-dec22"
    env = {
        "USER": user,
        "PATH": f"{tools}:/usr/bin:/bin",
        "CALLS": str(calls),
        "MAX_STEPS": "3",
        "EPOCHS": "1",
        "ARM": "mixed",
        "CHECK_ROWS": "bad",
        "CHAIN": "7",
        "BEVERIN_FAULT_INJECT": "1",
        "BEVERIN_SINGLE_EPOCH": "1",
        "BEVERIN_VALIDATION_SCAN": "bad",
        "BEVERIN_STABLE_STEP": "500",
        "DSPARK_TEN_FINAL_MARKER": "bad",
        "DSPARK_TEN_PARENT_SCRIPT": "bad",
        "DSPARK_TEN_LAST_VALIDATION": "bad",
        "DSPARK_TEN_REFUSED": "bad",
        "DSPARK_TEN_PENDING_SCRIPT": "bad",
        "DEPENDENCY": "afterany:999",
        "SBATCH_EXTRA": "--hold",
    }

    def attempt(mode="start", *args, **extra):
        result = subprocess.run(
            ["/bin/bash", str(launcher), mode, *args],
            env={**env, **extra},
            capture_output=True,
            text=True,
        )
        return result.returncode

    return attempt, env, calls, study, code, data, run_id


def test_start_exactly_one_fresh_scheduled_segment(tmp_path):
    attempt, env, calls, study, code, data, run_id = fake_launcher(tmp_path)
    sub = study / "submission"
    assert attempt("check") == 0
    assert attempt("resume") != 0
    assert attempt(QUEUE=f"dspark-70b-{run_id}") != 0
    assert attempt(HISTORY=f"123|dspark-70b-{run_id}") != 0
    assert attempt(REJECT="1") != 0
    run = study / "training/runs" / run_id
    run.mkdir(parents=True)
    assert attempt() != 0
    run.rmdir()
    assert not calls.exists()
    assert attempt() == 0
    assert attempt() != 0
    assert len(calls.read_text().splitlines()) == 1
    args = json.loads((sub / "sbatch-argv.json").read_text())["argv"]
    assert args[2:-1] == ["--parsable", "--no-requeue"]
    assert json.loads((sub / "sbatch-result.json").read_text())["stdout"] == "1234\n"
    script = Path(args[-1])
    subprocess.run(["bash", "-n", str(script)], check=True)
    batch = script.read_text()
    for expected in (
        "#SBATCH --time=06:00:00",
        "#SBATCH --nodes=16",
        "export EPOCHS=10\n",
        "export LR=3e-4",
        "export DSPARK_TEN_EPOCH=1",
        "export BEVERIN_SEGMENT_STEPS=640",
        "export BEVERIN_CHECKPOINT_RING=1",
        "export BEVERIN_SINGLE_EPOCH=0",
        f"export DATA={data}",
        f"export RUN_ID={run_id}",
        "21600 - 2400",
        "export DSPARK_TEN_PILOT=1",
        "scan_checkpoint.py",
    ):
        assert expected in batch
    for key in ("CHECK_ROWS", "MAX_STEPS", "BEVERIN_FAULT_INJECT", "BEVERIN_VALIDATION_SCAN"):
        assert f"export {key}=" not in batch

    # A second allocation must have distinct provenance and a successful predecessor.
    initial = (sub / "sbatch-argv.json").read_bytes()
    params = ["1234", "640", "6824", "b" * 64]
    history = f"1234|dspark-70b-{run_id}|COMPLETED|0:0"
    assert attempt("start", *params) != 0
    assert attempt("start", *params, HISTORY=history, REJECT="1") != 0
    assert attempt("start", *params, HISTORY=history, QUEUE=f"dspark-70b-{run_id}") != 0
    assert attempt("start", *params[:-1], "invalid", HISTORY=history) != 0
    assert attempt("check", *params, HISTORY=history) == 0
    assert len(calls.read_text().splitlines()) == 1
    assert attempt("start", *params, HISTORY=history) == 0
    assert attempt("start", *params, HISTORY=history) != 0
    assert len(calls.read_text().splitlines()) == 2
    assert (sub / "sbatch-argv.json").read_bytes() == initial
    after = study / "after-1234"
    args = json.loads((after / "sbatch-argv.json").read_text())["argv"]
    assert args[2:-1] == ["--parsable", "--no-requeue"]
    assert (after / "submit.cmd").read_text().endswith(" start " + " ".join(params) + "\n")
    resumed = Path(args[-1])
    assert resumed != script and script.read_text() == batch
    assert "export DSPARK_TEN_FINAL_MARKER=" not in resumed.read_text()
    assert "export DSPARK_TEN_PARENT_SCRIPT=" not in resumed.read_text()
    subprocess.run(["bash", "-n", str(resumed)], check=True)
    for expected in (
        "#SBATCH --time=24:00:00",
        "#SBATCH --nodes=16",
        "export EPOCHS=10\n",
        "export LR=3e-4",
        f"export DATA={data}",
        f"export RUN_ID={run_id}",
        f"export DATA_PROVENANCE={after}/data-provenance",
        "export DSPARK_TEN_PILOT=0",
        "export DSPARK_TEN_PREVIOUS=1234",
        "export DSPARK_TEN_FROM=640",
        "export DSPARK_TEN_SCAN=" + params[-1],
        "export BEVERIN_SEGMENT_STEPS=6824",
        "86400 - 2400",
        'ten_preflight.py" resume --hash',
        "scan_checkpoint.py",
    ):
        assert expected in resumed.read_text()

    # The validation-only form cannot re-run a completed or manually cancelled job.
    retry = ["validate-final", "5678", "c" * 64]
    for state in ("COMPLETED", "RUNNING", "CANCELLED", "FAILED"):
        assert attempt("start", *retry, HISTORY=f"5678|dspark-70b-{run_id}|{state}|0:0") != 0
    timeout = f"5678|dspark-70b-{run_id}|TIMEOUT|0:0"
    assert attempt("check", *retry, HISTORY=timeout) == 0
    assert len(calls.read_text().splitlines()) == 2
    assert attempt("start", *retry, HISTORY=timeout) == 0
    assert attempt("start", *retry, HISTORY=timeout) != 0
    assert len(calls.read_text().splitlines()) == 3
    argv = json.loads((study / "validate-5678/sbatch-argv.json").read_text())["argv"]
    subprocess.run(["bash", "-n", argv[-1]], check=True)
    validation = Path(argv[-1]).read_text()
    assert validation.index("before-validation-scan.json") < validation.index("train-node.sh")
    assert "export DSPARK_TEN_FROM=" not in validation
    for expected in (
        "#SBATCH --time=10:00:00",
        "export BEVERIN_ROLLBACK=0",
        "export MAX_ATTEMPTS=1",
        "export DSPARK_TEN_PREVIOUS=5678",
        "export DSPARK_TEN_FINAL_MARKER=" + retry[-1],
        "export BEVERIN_SEGMENT_STEPS=0",
        'ten_preflight.py" validate-final',
    ):
        assert expected in validation

    # One linked job, pinned to the actual script returned by Slurm for its predecessor.
    digest = hashlib.sha256(resumed.read_bytes()).hexdigest()
    params = ["after-ok", "7890", digest]
    active = f"7890|dspark-70b-{run_id}|PENDING"
    env["PARENT_SCRIPT"] = str(resumed)
    assert attempt("start", *params, QUEUE=active.replace("7890", "7891")) != 0
    assert attempt("start", *params, QUEUE=active + "\n" + active) != 0
    assert attempt("start", *params, QUEUE=active.replace("PENDING", "FAILED")) != 0
    assert attempt("start", "after-ok", "7890", "0" * 64, QUEUE=active) != 0
    assert attempt("check", *params, QUEUE=active.replace("PENDING", "RUNNING")) == 0
    assert len(calls.read_text().splitlines()) == 3
    assert attempt("start", *params, QUEUE=active) == 0
    assert attempt("start", *params, QUEUE=active) != 0
    assert len(calls.read_text().splitlines()) == 4
    argv = json.loads((study / "after-7890/sbatch-argv.json").read_text())["argv"]
    assert argv[2:-1] == ["--parsable", "--dependency=afterok:7890", "--no-requeue"]
    subprocess.run(["bash", "-n", argv[-1]], check=True)
    linked = Path(argv[-1]).read_text()
    assert "export DSPARK_TEN_REFUSED=" not in linked
    assert "export DSPARK_TEN_PARENT_SCRIPT=" + digest in linked
    assert "export DSPARK_TEN_PREVIOUS=7890" in linked
    assert "#SBATCH --time=18:00:00" in linked
    assert "64800 - 2400" in linked and "export BEVERIN_SEGMENT_STEPS=11176" in linked
    assert linked.index('ten_dependency.py" resolve') < linked.index(
        'ten_preflight.py" resume --hash'
    )
    assert linked.index('ten_preflight.py" resume --hash') < linked.index('train-node.sh"')
    assert "export DSPARK_TEN_LAST_VALIDATION=" not in linked

    # The real archive checks are exercised by test_epoch_results. Check the Slurm argument path.
    (code / SCRIPTS / "epoch_results.py").write_text(
        "def checked_validation(folder, epoch, plan, *, check_weights):\n"
        "    assert epoch == 0 and not check_weights\n"
    )
    folder = run / "checkpoints/epochs/epoch-0"
    folder.mkdir(parents=True)
    (folder / "validation.json").write_bytes(b"{}")
    validation_pin = hashlib.sha256(b"{}").hexdigest()
    parent = tmp_path / "parent.sbatch"
    parent.write_text(linked.replace("BEVERIN_SEGMENT_STEPS=11176", "BEVERIN_SEGMENT_STEPS=21467"))
    env["PARENT_SCRIPT"] = str(parent)
    params = ["after-ok", "7891", hashlib.sha256(parent.read_bytes()).hexdigest()]
    active = active.replace("7890", "7891")
    assert attempt("start", *params, QUEUE=active) != 0
    assert attempt("start", *params, "0" * 64, QUEUE=active) != 0
    assert attempt("check", *params, validation_pin, QUEUE=active) == 0
    assert len(calls.read_text().splitlines()) == 4
    assert attempt("start", *params, validation_pin, QUEUE=active) == 0
    assert len(calls.read_text().splitlines()) == 5
    argv = json.loads((study / "after-7891/sbatch-argv.json").read_text())["argv"]
    assert argv[2:-1] == ["--parsable", "--dependency=afterok:7891", "--no-requeue"]
    original = Path(argv[-1])
    crossing = Path(argv[-1]).read_text()
    assert "export DSPARK_TEN_LAST_VALIDATION=" + validation_pin in crossing
    assert "export BEVERIN_SEGMENT_STEPS=25574" in crossing
    assert "#SBATCH --time=24:00:00" in crossing and "86400 - 2400" in crossing
    subprocess.run(["bash", "-n", argv[-1]], check=True)

    # Only an identified failure before training can use a new submission directory.
    retry = ["7891", "21380", "25400", "b" * 64, "1234"]
    parent_ok = f"7891|dspark-70b-{run_id}|COMPLETED|0:0"
    failure = parent_ok + f"\n1234|dspark-70b-{run_id}|FAILED|1:0"
    assert attempt("check", *retry, HISTORY=parent_ok) != 0
    assert attempt("check", *retry, HISTORY=failure.replace("FAILED", "CANCELLED")) != 0
    assert attempt("check", *retry, HISTORY=failure, QUEUE=active) != 0
    assert attempt("start", *retry, HISTORY=failure, REJECT="1") != 0
    initial = (study / "after-7891/sbatch-result.json").read_bytes()
    assert attempt("check", *retry, HISTORY=failure) == 0
    assert len(calls.read_text().splitlines()) == 5
    assert attempt("start", *retry, HISTORY=failure) == 0
    assert attempt("start", *retry, HISTORY=failure) != 0
    assert len(calls.read_text().splitlines()) == 6
    assert (study / "after-7891/sbatch-result.json").read_bytes() == initial
    dst = study / "after-7891-retry-1234"
    argv = json.loads((dst / "sbatch-argv.json").read_text())["argv"]
    assert argv[2:-1] == ["--parsable", "--no-requeue"]
    retry_script = Path(argv[-1]).read_text()
    assert "export DSPARK_TEN_REFUSED=1234" in retry_script
    assert "export DSPARK_TEN_FROM=21380" in retry_script
    assert "export BEVERIN_SEGMENT_STEPS=25400" in retry_script
    assert f"export DATA_PROVENANCE={dst}/data-provenance" in retry_script
    assert "export DSPARK_TEN_PARENT_SCRIPT=" not in retry_script
    assert "export DSPARK_TEN_PENDING_SCRIPT=" not in retry_script
    assert original.read_text() == crossing

    # A pending validation can only have one serial successor, pinned to Slurm's copy.
    env["PARENT_SCRIPT"] = str(original)
    pin = hashlib.sha256(original.read_bytes()).hexdigest()
    waiting = ["8000", "21460", "25400", "d" * 64, "7891", pin]
    ok = parent_ok.replace("7891", "8000")
    assert attempt("check", *waiting, HISTORY=ok) != 0
    assert attempt("check", *waiting, HISTORY=ok, QUEUE=active.replace("7891", "7000")) != 0
    assert attempt("check", *waiting, HISTORY=ok, QUEUE=active.replace("PENDING", "RUNNING")) != 0
    assert attempt("check", *waiting, HISTORY=ok, QUEUE=active + "\n" + active) != 0
    assert attempt("check", *waiting[:-1], "0" * 64, HISTORY=ok, QUEUE=active) != 0
    assert attempt("check", *waiting, QUEUE=active) != 0
    assert attempt("check", *waiting, HISTORY=ok, QUEUE=active) == 0
    assert len(calls.read_text().splitlines()) == 6
    assert attempt("start", *waiting, HISTORY=ok, QUEUE=active) == 0
    assert attempt("start", *waiting, HISTORY=ok, QUEUE=active) != 0
    assert len(calls.read_text().splitlines()) == 7
    dst = study / "after-8000-retry-7891"
    argv = json.loads((dst / "sbatch-argv.json").read_text())["argv"]
    assert argv[2:-1] == ["--parsable", "--dependency=afterany:7891", "--no-requeue"]
    script = Path(argv[-1]).read_text()
    assert "export DSPARK_TEN_REFUSED=7891" in script
    assert "export DSPARK_TEN_PENDING_SCRIPT=" + pin in script
    assert "export DSPARK_TEN_FROM=21460" in script
    assert script.index('ten_preflight.py" resume --hash') < script.index("train-node.sh")
    assert original.read_text() == crossing


@pytest.mark.parametrize("state", ("PENDING|0|0", "FAILED|16|6", "CANCELLED by 999|0|0"))
def test_reopen_only_the_verified_quota_rejection(tmp_path, state):
    attempt, env, calls, study, _, _, run = fake_launcher(tmp_path)
    results = ROOT / "results/70b/dspark/thinking-on-10ep-20261222"
    original = results / "rejected-20261229T192034Z"
    rejected = study / "after-826445-retry-828188"
    rejected.mkdir()
    files = ("submit.cmd", "sbatch-argv.json", "sbatch-result.json")
    for name in files:
        shutil.copyfile(original / name, rejected / name)
    history = f"826445|dspark-70b-{run}|COMPLETED|0:0"
    args = (original / "submit.cmd").read_text().split()[3:]
    pending = state.startswith("PENDING")
    if state.startswith("FAILED"):
        history += f"\n828188|dspark-70b-{run}|FAILED|1:0"
        args.pop()
    quota = (original / "quota.txt").read_text()
    current = "828188|" + state
    env.update(
        HISTORY=history,
        RECENT=current,
        QUEUE=f"828188|dspark-70b-{run}|PENDING" if pending else "",
        PARENT_SCRIPT=str(results / "828188/launch.sbatch"),
        QUOTA=quota.replace("1324182*", "999999"),
    )
    assert attempt("start", *args) != 0
    assert attempt("start-quota", *args, RECENT=current + "\n828500|FAILED|16|60") != 0
    assert attempt("start-quota", *args, RECENT="828188|CANCELLED|16|0") != 0
    assert attempt("start-quota", *args, RECENT="828188|CANCELLED|0|1") != 0
    assert attempt("start-quota", *args, QUEUE=f"828500|dspark-70b-{run}|PENDING") != 0
    assert attempt("start-quota", args[0], "21461", *args[2:]) != 0
    for bad in ("", quota, quota.replace("1324182*", "1000000")):
        assert attempt("start-quota", *args, QUOTA=bad) != 0
    for name in files:
        (rejected / name).write_text("{}")
        assert attempt("start-quota", *args) != 0
        shutil.copyfile(original / name, rejected / name)
    if state.startswith("CANCELLED"):
        assert attempt("start-quota", *args[:-1], "") != 0
        log = study / f"training/logs/dspark-70b-{run}-828188.out"
        log.parent.mkdir(parents=True)
        log.touch()
        assert attempt("start-quota", *args) != 0
        log.unlink()
    assert attempt("check-quota", *args) == 0
    assert not calls.exists()
    assert attempt("start-quota", *args) == 0
    assert attempt("start-quota", *args) != 0
    assert len(calls.read_text().splitlines()) == 1
    dst = study / (rejected.name + "-after-quota")
    argv = json.loads((dst / "sbatch-argv.json").read_text())["argv"]
    deps = ["--dependency=afterany:828188"] if pending else []
    assert argv[2:-1] == ["--parsable", *deps, "--no-requeue"]
    batch = Path(argv[-1]).read_text()
    assert ("export DSPARK_TEN_PENDING_SCRIPT=" in batch) == (len(args) == 6)
    assert "export DSPARK_TEN_REFUSED=828188" in batch
    assert "export DSPARK_TEN_FROM=21460" in batch
    assert "export BEVERIN_SEGMENT_STEPS=25400" in batch
    assert f"export DATA_PROVENANCE={dst}/data-provenance" in batch
    for name in files:
        assert (rejected / name).read_bytes() == (original / name).read_bytes()


def test_return_uses_recovery_tree_and_one_request(tmp_path):
    attempt, env, calls, study, _, _, run = fake_launcher(tmp_path)
    (study / "clariden-claim-4346115").mkdir()
    assert attempt("start") != 0
    scratch = "1 500 0 - 970000 1000000 0 -"
    env.update(
        RECENT="828188|FAILED|16|19", QUOTA=scratch, HISTORY=f"828188|dspark-70b-{run}|FAILED|1:0"
    )
    log = study / f"training/logs/dspark-70b-{run}-828188.out"
    log.parent.mkdir(parents=True)
    log.write_text("unrecognized exit")
    results = ROOT / "results/70b/dspark/thinking-on-10ep-20261222"
    params = ["4346115", "21993", "25400", "f" * 64]
    assert attempt("start", *params) != 0
    assert attempt("start-return") != 0
    assert attempt("start-return", *params) != 0
    shutil.copyfile(results / "828188/preflight/job.out", log)
    assert attempt("start-return", *params, HISTORY="") != 0
    assert attempt("start-return", *params, REJECT="1") != 0
    assert attempt("start-return", *params, QUOTA=scratch.replace("970000", "1638240*")) != 0
    assert attempt("start-return", *params, QUEUE=f"828188|dspark-70b-{run}|PENDING") != 0
    for state in ("PENDING|0|0", "CANCELLED|0|1", "CANCELLED|16|0", "FAILED|16|1"):
        assert attempt("start-return", *params, RECENT="828188|" + state) != 0
    for n, value in ((1, "21460"), (2, "29535")):
        modified = params.copy()
        modified[n] = value
        assert attempt("start-return", *modified) != 0
    deployed = study / f"training/runs/{run}/deployments/828188"
    deployed.mkdir(parents=True)
    assert attempt("start-return", *params) != 0
    deployed.rmdir()
    assert attempt("check-return", *params) == 0
    assert not calls.exists()
    assert attempt("start-return", *params) == 0
    assert attempt("start-return", *params) != 0
    assert len(calls.read_text().splitlines()) == 1
    folder = study / "after-4346115"
    args = json.loads((folder / "sbatch-argv.json").read_text())["argv"]
    assert args[2:-1] == ["--parsable", "--no-requeue"]
    batch = Path(args[-1])
    subprocess.run(["bash", "-n", str(batch)], check=True)
    work = study / "clariden-recovery-4346115-08569c9035ca7242db0f4975b7b74e8d503bd721/training"
    script = batch.read_text()
    for expected in (
        "#SBATCH --time=22:15:00",
        "#SBATCH --nodes=16",
        "#SBATCH --partition=mi300",
        f"export WORK={work}\n",
        f"export DSPARK_DIR={work}\n",
        "export EPOCHS=10\n",
        "export DSPARK_TEN_PREVIOUS=4346115\n",
        "export DSPARK_TEN_FROM=21993\n",
        "export BEVERIN_SEGMENT_STEPS=25400\n",
        "80100 - 2400",
        "export MAX_ATTEMPTS=1\n",
        "export BEVERIN_ROLLBACK=0\n",
        "export BEVERIN_CHECKPOINT_RING=1\n",
        f"export DATA_PROVENANCE={folder}/data-provenance\n",
    ):
        assert expected in script
    assert script.index('ten_preflight.py" resume --hash') < script.index("train-node.sh")
    env["PARENT_SCRIPT"] = str(batch)
    digest = hashlib.sha256(batch.read_bytes()).hexdigest()
    pending = f"7890|dspark-70b-{run}|PENDING"
    assert attempt("start-return", "after-ok", "7890", digest, QUEUE=pending) == 0
    argv = json.loads((study / "after-7890/sbatch-argv.json").read_text())["argv"]
    assert "--dependency=afterok:7890" in argv
    next_job = Path(argv[-1]).read_text()
    assert f"export WORK={work}\n" in next_job
    assert "export BEVERIN_SEGMENT_STEPS=31355\n" in next_job
