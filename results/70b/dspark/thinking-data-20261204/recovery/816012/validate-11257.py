"""One approved independent scan and one validation-only allocation for 814888."""

import fcntl
import hashlib
import json
import os
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

receipt = Path(__file__).resolve().parent
root = receipt.parents[1]
prior = root / "provenance/step6840-dec19"
revision = "63a042b8aec786ad30023c0839c4ae05b47745df"
code = Path("/iopsstor/scratch/cscs/faruk_zahiragic/apertus-70b-thinking-dec04/src") / revision
scripts = code / "methods/dspark/train/thinking-on"
sys.path.insert(0, str(scripts))
from control import Driver, command  # noqa: E402
from pilot_gate import file_hash  # noqa: E402
from smoke_binding import verify  # noqa: E402


def read(path):
    return json.loads(path.read_text())


def main(mode):
    if not __debug__ or mode not in ("check", "scan", "check-validate", "validate"):
        raise RuntimeError("explicit operation and assertions required")
    os.umask(0o007)
    names = {
        "scan": "opb70b-scan-on-only",
        "validate": "dspark-70b-opb70b-dec04-on-only",
    }
    scan_key = "scan:on-only:11257"
    run = root / "training/runs/opb70b-dec04-on-only"
    ck = run / "checkpoints"
    live = ck / "0"
    dep = run / "deployments/814888"
    with (root / "provenance/step528-dec16/resume.lock").open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        driver = Driver(SimpleNamespace(campaign=receipt, role="beverin"))
        assert driver.root == code and (code / "REVISION").read_text().strip() == revision
        assert not driver.intents and driver.finished("814888") == ["CANCELLED"]
        assert not any(driver.active(n) for n in names.values())
        assert (
            file_hash(root / "control/beverin.json")
            == "942e1ba96cb0091f9553a077107e810b9634c89905898eb6953c2ef30e702e17"
        )
        assert (
            file_hash(prior / "control/beverin.json")
            == "83e03438f8d0f7ea50666499b411c4ca01371f33dab00c061adcaaf741761c7a"
        )
        assert (
            read(prior / "control/beverin.json")["history"]["train:on-only:6840"][-1]["id"]
            == "814888"
        )
        assert (
            file_hash(receipt / "cancel-result.json")
            == "c77873354dc8c3bae42f924c39297f01aa716fb1ea1e4c1a1112a9371186d0ea"
        )
        assert not (root / "heads/on-only").exists()
        assert not any((d / "control/PAUSE").exists() for d in (root, prior, receipt))
        for path in (
            ck / "numerical-failure.json",
            ck / "save-rejected.json",
            ck / "single-epoch-complete.json",
            ck / "checkpoint_best",
            live / "val_metrics.json",
            ck / "epochs/epoch-0/val_metrics.json",
        ):
            assert not path.exists() and not path.is_symlink(), path
        assert (
            file_hash(ck / "rollback-ledger.json")
            == file_hash(receipt / "rollback-ledger.json")
            == "e8e7b59b431763ac22a34f3fc72f2a3a7be4e4247ff5d3d678aaf843ec0f8422"
        )
        assert (
            file_hash(ck / ".rollback-action.json")
            == file_hash(receipt / "rollback-action.json")
            == "e45f00241b0af67286f6ec99cea990999a1ffb2fa081e47b521e2086773812a2"
        )
        assert (ck / "epoch0_end").resolve() == live
        assert read(live / "training_state.json") == dict(epoch=0, local_step=0, global_step=11257)
        assert (
            file_hash(live / "verified-finite.json")
            == "47eaf58bbd154b66b3a07637e542f11938a9f29111b58bd9471c9f06f5b54a54"
        )
        marker = read(live / "verified-finite.json")
        assert marker["finite"] is True and marker["world_size"] == 32
        assert marker["job_id"] == "814888" and marker["global_step"] == 11257
        assert marker["learning_rates"] == [0, 0]
        assert (
            file_hash(live / "scheduler_state_dict.pt")
            == "c53643ca1a37c716ccb41cba19c8ebc68b2d7f47058d7f1baf6b7b1abc7e0e76"
        )
        assert (
            file_hash(live / "config.json")
            == "962fe2e28df9cfc38b4f1947c3cf8eb5eb18341cb1d0ad65084b41511bd3ffeb"
        )
        for name in (*marker["files"], "verified-finite.json", "config.py"):
            path = live / name
            assert path.samefile(receipt / "checkpoint-814888" / name)
            assert path.stat().st_mtime < (receipt / "cancel-result.json").stat().st_mtime
            if name in marker["files"]:
                assert path.stat().st_size == marker["files"][name] > 0
        for filename in (
            "config.json",
            "model.safetensors",
            "training_state.json",
            "verified-finite.json",
        ):
            assert (live / filename).samefile(ck / "epochs/epoch-0" / filename)
        archive = root / "provenance" / ("source-" + revision + ".tar.gz")
        assert (
            file_hash(archive) == "c4ce653f2516fdc3e865ecd4d7f4917f865c4c2dafc1315ce51591d3f54590d6"
        )
        with tarfile.open(archive) as src:
            checked = 0
            for entry in src:
                if entry.isfile():
                    assert src.extractfile(entry).read() == (code / entry.name).read_bytes(), (
                        entry.name
                    )
                    checked += 1
        data = root / "matched/on-only"
        assert (
            file_hash(data.parent / "comparison.json")
            == "a35f5bda41ba0435e5af4d51d4d067c7ab3d0228fe9ff438c6aaa3e8a8e746df"
        )
        assert (
            file_hash(data / "dataset-manifest.json")
            == "bc8969458c2c17eb632bca4cd034bfb08926015616820ef1559ee7ffd68e075f"
        )
        manifest = read(data / "dataset-manifest.json")
        for f in manifest:
            assert (data / f).stat().st_size > 0
            if f.endswith(".arrow"):
                assert (data / f).stat().st_mtime < (
                    dep / "initial-training-state.json"
                ).stat().st_mtime
            else:
                assert file_hash(data / f) == manifest[f]
        smoke = root / "provenance/runtime-admission-777616"
        runtime = verify(smoke, code)
        assert runtime == file_hash(root / "training/runtime-admission-on-only.json")
        assert runtime == "0f232e72e0c05cbc6918fb9960f3378538657cf5be9f93dcb9054eae2ccac58b"
        assert checked == 122
        ref = "7046ac63fac4eeb218dc2e92a385c7d1ec8c4e00"
        trainer = code.parents[1] / ("trainer-" + ref)
        git = ["git", "-C", str(trainer)]
        assert command(git + ["rev-parse", "HEAD"]).strip() == ref
        assert not command(git + ["ls-files", "--deleted"])
        assert (
            hashlib.sha256(command(git + ["diff", "HEAD"]).encode()).hexdigest()
            == "2314568c56ec7185d7b0db22926761d6e082c455dd2dbe8cfb9fa41c5026ed50"
        )
        assert not [
            k
            for k in os.environ
            if k.startswith(("BEVERIN_", "SBATCH_", "DSPARK_"))
            or k in {"TARGET_MODEL", "EDF", "DEPENDENCY", "STALL_MINUTES"}
        ]
        env = dict(CAMPAIGN=str(root), ARM="on-only", CHAIN="1")
        submissions = receipt / "control/submissions"
        if mode in ("check", "scan"):
            assert not driver.history and not submissions.exists()
            env.update(
                MODE="scan",
                RECOVERY_REASON="independently check the saved final checkpoint of 814888",
            )
        else:
            assert list(driver.history) == [scan_key] and len(driver.history[scan_key]) == 1
            entry = driver.history[scan_key][0]
            scan_id = entry["id"]
            assert scan_id.isdecimal() and driver.finished(scan_id) == ["COMPLETED"]
            assert list(submissions.iterdir()) == [submissions / entry["tag"]]
            accepted = read(submissions / entry["tag"] / "sbatch-result.json")
            assert (
                accepted["returncode"] == 0 and accepted["stdout"].split(";")[0].strip() == scan_id
            )
            path = run / "deployments" / ("scan-" + scan_id) / "finiteness-scan.json"
            report = read(path)
            assert report["finite"] is True and report["checkpoint"] == str(live)
            assert report["verified_finite_marker"] == marker
            assert report["sha256"].keys() == marker["files"].keys()
            for name, digest in report["sha256"].items():
                assert len(digest) == 64 and int(digest, 16) > 0
                if name not in ("optimizer_state_dict.pt", "model.safetensors"):
                    assert file_hash(live / name) == digest
            print("Finite scan", scan_id, file_hash(path), flush=True)
            env.update(
                MODE="validate",
                VALIDATION_SCAN_JOB=scan_id,
                RUNTIME_SMOKE=str(smoke),
                RUNTIME_SMOKE_SHA256=runtime,
                RECOVERY_REASON="step 11257 validation only after 814888 watchdog stop",
            )
        print(
            f"Verified {checked} source files, runtime, packs and checkpoint 11257",
            flush=True,
        )
        if mode in names:
            assert mode == env["MODE"] and not (root / "control/PAUSE").exists()
            assert not any(driver.active(n) for n in names.values())
            key = mode + ":on-only:11257"
            assert key not in driver.history and not driver.intents
            print(driver.submit(key, names[mode], ["bash", scripts / "campaign.sh"], env))


if __name__ == "__main__":
    main(*sys.argv[1:])
