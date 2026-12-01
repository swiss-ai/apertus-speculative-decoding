import json
import sys

import pytest
import yaml
from platform_kgrid_fakes import (
    HERE,
    ROOT,
    campaign_values,
    configmap,
    load_module,
    metrics,
    mode_pod,
    models,
    start_record,
)

from apertus_bench import platform_kgrid as kgrid
from apertus_bench import task_speed


@pytest.fixture
def cli():
    return load_module(HERE / "campaign.py", "campaign_cli")


def _run(cli, monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["campaign.py", *map(str, argv)])
    cli.main()


def test_plan_refuses_placeholders_and_never_rewrites_a_started_plan(cli, tmp_path, monkeypatch):
    root = tmp_path / "campaign"
    with pytest.raises(SystemExit, match="fill these"):
        _run(cli, monkeypatch, "plan", "--campaign-dir", root)
    filled = tmp_path / "campaign.yaml"
    filled.write_text(yaml.safe_dump(campaign_values()))
    _run(cli, monkeypatch, "--campaign-file", filled, "plan", "--campaign-dir", root)
    plan = json.loads((root / "campaign-plan.json").read_text())
    assert len(plan["windows"]) == 16 and len(plan["toggles"]) == 17  # + scale-down
    # A replacement block is appended; the planned blocks stay as they were.
    _run(
        cli,
        monkeypatch,
        "--campaign-file",
        filled,
        "plan",
        "--campaign-dir",
        root,
        "--replace",
        "5=2",
    )
    amended = json.loads((root / "campaign-plan.json").read_text())
    assert amended["windows"][:16] == plan["windows"] and len(amended["windows"]) == 20
    assert amended["created"] == plan["created"]
    # Planning again keeps the earlier replacement.
    _run(cli, monkeypatch, "--campaign-file", filled, "plan", "--campaign-dir", root)
    assert json.loads((root / "campaign-plan.json").read_text())["windows"] == amended["windows"]
    with pytest.raises(SystemExit, match="different plan"):  # re-points block 5's order
        _run(
            cli,
            monkeypatch,
            "--campaign-file",
            filled,
            "plan",
            "--campaign-dir",
            root,
            "--replace",
            "5=1",
        )
    changed = tmp_path / "changed.yaml"
    changed.write_text(yaml.safe_dump(campaign_values(blocks=3)))
    with pytest.raises(SystemExit, match="changed since the plan"):
        _run(cli, monkeypatch, "--campaign-file", changed, "plan", "--campaign-dir", root)


def test_status_and_next_on_an_empty_campaign(cli, tmp_path, monkeypatch, capsys):
    root = tmp_path / "campaign"
    filled = tmp_path / "campaign.yaml"
    filled.write_text(yaml.safe_dump(campaign_values()))
    _run(cli, monkeypatch, "--campaign-file", filled, "plan", "--campaign-dir", root)
    capsys.readouterr()
    _run(cli, monkeypatch, "--campaign-file", filled, "next", "--campaign-dir", root)
    out = capsys.readouterr().out
    assert "block 1, position 1, mode plain" in out and "replicas: 1, SPEC_K=0" in out
    _run(cli, monkeypatch, "--campaign-file", filled, "status", "--campaign-dir", root, "--json")
    status = json.loads(capsys.readouterr().out)
    assert status["next"]["index"] == 1 and status["complete_blocks"] == []


def test_campaign_estimate_from_the_clariden_sweeps(cli):
    campaign = kgrid.load_campaign(HERE / "campaign.yaml")
    suite = task_speed.load_suite(ROOT / campaign["suite"])
    result = cli.estimate(campaign, suite, cli.SWEEPS, cli.REFERENCE_8B)
    windows = result["windows"]
    # plain is the slowest window; every window between 1 and 4 hours
    assert max(windows, key=lambda m: windows[m]["total"]) == "plain"
    assert all(3600 < w["total"] < 4 * 3600 for w in windows.values())
    assert result["pod_restarts"] == 16
    assert result["campaign_seconds"] == pytest.approx(result["measurement_seconds"] + 16 * 1800)


def test_adopt_keeps_every_local_file_and_reject_moves_the_window(cli, tmp_path, monkeypatch):
    root = tmp_path / "c"
    window = root / "block-1" / "dspark-k3" / "a" / "a" / "c1"
    window.mkdir(parents=True)
    (window / "summary.json").write_text("{}")
    (root / "windows.json").write_text(json.dumps([{"block": 1, "arm": "dspark-k3", "index": 2}]))
    fetched = tmp_path / "fetched"
    for c in ("c1", "c8"):
        (fetched / "a" / "a" / c).mkdir(parents=True)
        (fetched / "a" / "a" / c / "summary.json").write_text("{}")
    _run(
        cli,
        monkeypatch,
        "adopt",
        "--campaign-dir",
        root,
        "--fetched",
        fetched,
        "--block",
        1,
        "--mode",
        "k3",
    )
    assert (root / "block-1" / "dspark-k3" / "a" / "a" / "c8" / "summary.json").exists()
    changed = tmp_path / "changed"
    (changed / "a" / "a" / "c1").mkdir(parents=True)
    (changed / "a" / "a" / "c1" / "summary.json").write_text('{"other": 1}')
    with pytest.raises(SystemExit, match="lose or change"):
        _run(
            cli,
            monkeypatch,
            "adopt",
            "--campaign-dir",
            root,
            "--fetched",
            changed,
            "--block",
            1,
            "--mode",
            "k3",
        )
    _run(
        cli,
        monkeypatch,
        "reject-window",
        "--campaign-dir",
        root,
        "--block",
        1,
        "--mode",
        "k3",
        "--reason",
        "engine restart",
    )
    assert not (root / "block-1" / "dspark-k3").exists()
    moved = list((root / "block-1" / "rejected").iterdir())
    assert len(moved) == 1 and (moved[0] / "rejected-window.json").exists()
    assert json.loads((root / "windows.json").read_text()) == []


def test_shell_env_quotes_the_platform_settings(cli, tmp_path, monkeypatch, capsys):
    with pytest.raises(SystemExit, match="platform.pin_node"):
        _run(cli, monkeypatch, "shell-env")
    filled = tmp_path / "campaign.yaml"
    filled.write_text(yaml.safe_dump(campaign_values()))
    _run(cli, monkeypatch, "--campaign-file", filled, "shell-env")
    env = dict(line.split("=", 1) for line in capsys.readouterr().out.splitlines())
    assert env["MODES"] == "'plain=0 k3=3 k5=5 k7=7'" and env["PIN_NODE"] == "n1"
    assert env["CORPUS_SHA256"] == campaign_values()["corpus"]["sha256"]


def _toggle(tmp_path, mode, **changes):
    """What pod-window.sh gates collects after a toggle to ``mode``."""
    out = tmp_path / f"toggle-{mode}"
    (out / "start").mkdir(parents=True)
    pod_object, configmap_object = mode_pod(mode)
    old = json.loads(json.dumps(pod_object))
    old["metadata"]["deletionTimestamp"] = "2026-12-02T00:00:00Z"  # the previous mode's pod
    (out / "pods.json").write_text(json.dumps({"items": [old, pod_object]}))
    (out / "configmap.json").write_text(json.dumps(changes.get("configmap", configmap_object)))
    ids = changes.get("ids", models(mode))
    listing = {"data": [{"id": i, "max_model_len": 32768} for i in ids]}
    (out / "models.json").write_text(json.dumps(listing))
    (out / "metrics.prom").write_text(metrics(k=kgrid.MODES[mode], model=ids[0]))
    record = changes.get("record", start_record(mode))
    for name, value in record.items():
        (out / "start" / f"{name}.json").write_text(json.dumps(value))
    (out / "gpu-uuids.txt").write_text("\n".join(changes.get("gpus", ["G1", "G2", "G3", "G4"])))
    return out


def _filled(tmp_path):
    filled = tmp_path / "campaign.yaml"
    filled.write_text(yaml.safe_dump(campaign_values()))
    return filled


def test_gates_resolve_the_hashed_configmap_and_pass_a_good_toggle(
    cli, tmp_path, monkeypatch, capsys
):
    filled, out = _filled(tmp_path), _toggle(tmp_path, "k5")
    _run(cli, monkeypatch, "--campaign-file", filled, "refs", "--toggle-dir", out)
    refs = dict(line.split("=", 1) for line in capsys.readouterr().out.splitlines())
    pod_object, configmap_object = mode_pod("k5")
    assert refs["POD"] == pod_object["metadata"]["name"] and refs["POD_UID"] == "u-k5"
    assert refs["MODE_CONFIGMAP"] == configmap_object["metadata"]["name"]
    assert refs["RUNTIME_CONFIGMAPS"] == "vllm-apertus-v1p5-70b-dspark-e10-runtime-abc123"
    assert json.loads((out / "pod.json").read_text())["metadata"]["uid"] == "u-k5"
    _run(
        cli,
        monkeypatch,
        "--campaign-file",
        filled,
        "check-gates",
        "--toggle-dir",
        out,
        "--block",
        1,
        "--mode",
        "k5",
    )
    gates = json.loads((out / "gates.json").read_text())
    assert gates["passed"] and gates["spec_k"] == 5 and gates["served_models"] == models("k5")
    assert gates["serving_identity"] == kgrid.serving_identity(*mode_pod("plain"))


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"configmap": configmap("3")}, "pod reads"),  # the old mode's ConfigMap
        ({"ids": models("k3")}, "expected only"),  # the Service still serves k3
        ({"record": start_record("k5", passed=False)}, "verification"),
        ({"record": start_record("k3")}, "spec_k"),
        ({"gpus": ["G1", "G2"]}, "TP is 4"),
    ],
)
def test_gates_fail_closed(cli, tmp_path, monkeypatch, changes, match):
    filled, out = _filled(tmp_path), _toggle(tmp_path, "k5", **changes)
    _run(cli, monkeypatch, "--campaign-file", filled, "refs", "--toggle-dir", out)
    with pytest.raises(SystemExit, match=match):
        _run(
            cli,
            monkeypatch,
            "--campaign-file",
            filled,
            "check-gates",
            "--toggle-dir",
            out,
            "--block",
            1,
            "--mode",
            "k5",
        )
    assert json.loads((out / "gates.json").read_text())["passed"] is False


def test_gates_refuse_while_the_node_is_unconfirmed(cli, tmp_path, monkeypatch):
    out = _toggle(tmp_path, "plain")
    (out / "pod.json").write_text(json.dumps(mode_pod("plain")[0]))
    with pytest.raises(SystemExit, match="platform.pin_node"):
        _run(cli, monkeypatch, "check-gates", "--toggle-dir", out, "--block", 1, "--mode", "plain")
