import itertools
import json

import pytest
from platform_kgrid_fakes import (
    CKPT,
    DIGEST,
    HERE,
    ROOT,
    SECRET,
    WEIGHTS,
    FakeEngine,
    campaign_values,
    configmap,
    load_module,
    metrics,
    mode_pod,
    models,
    pod,
    run_block,
    start_record,
    tiny_campaign,
    window_args,
)

from apertus_bench import platform_kgrid as kgrid
from apertus_bench import task_speed
from apertus_bench.platform_window import run_window

# ---------------------------------------------------------------------------
# Plan


def test_schedule_is_a_williams_square():
    windows = kgrid.schedule(4)
    assert len(windows) == 16
    assert [w["index"] for w in windows] == list(range(1, 17))
    rows = [[w["mode"] for w in windows if w["block"] == b] for b in range(1, 5)]
    for position in range(4):  # every mode once in every position
        assert sorted(row[position] for row in rows) == sorted(kgrid.MODES)
    pairs = [(a, b) for row in rows for a, b in itertools.pairwise(row)]
    assert len(set(pairs)) == 12  # every mode follows every other mode exactly once
    sequence = [w["mode"] for w in windows]
    assert all(a != b for a, b in itertools.pairwise(sequence))  # also across blocks
    assert sequence[0] == "plain"
    assert {w["arm"] for w in windows} == {"plain", "dspark-k3", "dspark-k5", "dspark-k7"}


def test_toggles_start_a_fresh_pod_before_every_window_and_end_at_zero():
    windows = kgrid.schedule(4)
    steps = kgrid.toggles(windows)
    assert [s["action"] for s in steps] == ["scale-up"] + ["set"] * 15 + ["scale-down"]
    assert steps[-1] == {"before_window": None, "action": "scale-down", "mode": None}
    assert kgrid.pod_starts(steps) == 16
    repeated = [{**windows[0], "index": 2}, *windows[:1]]  # a mode that repeats
    assert [s["action"] for s in kgrid.toggles(repeated)][:2] == ["scale-up", "restart"]


def test_replacement_block_repeats_the_order_of_the_block_it_replaces():
    windows = kgrid.schedule(4, {5: 2})
    order = {b: [w["mode"] for w in windows if w["block"] == b] for b in (2, 5)}
    assert order[5] == order[2]
    assert all(w["replaces_block"] == 2 for w in windows if w["block"] == 5)
    with pytest.raises(ValueError):
        kgrid.schedule(4, {3: 2})


def test_frozen_campaign_uses_the_manifests_and_leaves_only_the_node_open():
    campaign = kgrid.load_campaign(HERE / "campaign.yaml")
    assert kgrid.placeholders(campaign) == ["platform.pin_node"]
    assert campaign["target"] == {
        "model": "swiss-ai/Apertus-v1.5-70B",
        "revision": "aeba489e0809b4d72f8fc69701af66cd545f7ec3",
        "tensor_parallel_size": 4,
    }
    assert campaign["drafter"]["checkpoint_sha256"] == CKPT
    assert campaign["drafter"]["model_safetensors_sha256"] == WEIGHTS
    assert campaign["engine"] == {
        "enable_prefix_caching": False,
        "gpu_memory_utilization": 0.8,
        "max_model_len": 32768,
        "max_num_batched_tokens": 16384,
        "max_num_seqs": 256,
    }
    for mode in kgrid.MODES:
        assert kgrid.served_models(campaign, mode) == models(mode)
    platform = campaign["platform"]
    assert platform["namespace"] == "rob-poc" and platform["container"] == "vllm"
    assert platform["service_url"] == "http://vllm-apertus-v1p5-70b-dspark-e10.rob-poc.svc:8080"
    assert platform["image_digest"] == f"sha256:{DIGEST}" and platform["require_mesh_off"]
    suite = task_speed.load_suite(ROOT / campaign["suite"])
    assert len(suite["slices"]) == 28 and suite["concurrencies"] == [1, 8, 32, 128]
    assert [task_speed.requests_for(suite, c) for c in suite["concurrencies"]] == [32, 32, 64, 256]


# ---------------------------------------------------------------------------
# Identity and checks


def test_pod_identity_and_pod_checks():
    campaign = campaign_values()
    identity = kgrid.pod_identity(pod(), "vllm")
    assert identity["image_digest"] == f"sha256:{DIGEST}"
    assert (identity["node"], identity["gpus"], identity["ready"]) == ("n1", 4, True)
    kgrid.check_pod(identity, campaign)
    for bad, match in (
        (pod(node="n2"), "pins n1"),
        (pod(ready=False), "Ready"),
        (pod(gpus=8), "TP is 4"),
        (pod(digest="0" * 64), "pins sha256"),
        (pod(checkpoint=WEIGHTS), "checkpoint_sha256"),
        (pod(weights=CKPT), "model_safetensors_sha256"),
    ):
        with pytest.raises(kgrid.WindowError, match=match):
            kgrid.check_pod(kgrid.pod_identity(bad, "vllm"), campaign)
    with pytest.raises(kgrid.WindowError, match="container"):
        kgrid.pod_identity(pod(), "other")


def test_mode_configmap_is_the_one_the_pod_reads_and_off_the_gateway():
    campaign = campaign_values()
    plain_pod, plain_cm = mode_pod("plain")
    assert kgrid.check_mode_configmap(plain_pod, plain_cm, campaign) == plain_cm["metadata"]["name"]
    assert kgrid.configmap_spec_k(plain_cm) == 0
    assert kgrid.configmap_spec_k(configmap(" 7 ")) == 7
    with pytest.raises(kgrid.WindowError, match="pod reads"):  # another mode's ConfigMap
        kgrid.check_mode_configmap(plain_pod, configmap("3"), campaign)
    with pytest.raises(kgrid.WindowError, match="gateway"):
        kgrid.check_mode_configmap(plain_pod, configmap("0", mesh="1"), campaign)
    # A pod that reads SPEC_K from some other ConfigMap.
    foreign = pod(spec_k="0")
    foreign["spec"]["containers"][0]["env"][0]["valueFrom"]["configMapKeyRef"]["name"] = "other-1"
    with pytest.raises(kgrid.WindowError, match="not the campaign"):
        kgrid.check_mode_configmap(foreign, configmap("0", name="other-1"), campaign)
    with pytest.raises(kgrid.WindowError, match="no SPEC_K"):
        kgrid.configmap_spec_k({"metadata": {"name": "cm"}, "data": {}})
    with pytest.raises(kgrid.WindowError, match="draft length"):
        kgrid.configmap_spec_k(configmap("seven"))


def test_serving_identity_ignores_only_the_mode():
    same = kgrid.serving_identity(*mode_pod("k3"))
    for mode in ("plain", "k5", "k7"):  # hash-suffixed mode ConfigMap, other pod: same stack
        assert kgrid.serving_identity(*mode_pod(mode)) == same
    k3_pod, k3_cm = mode_pod("k3")
    assert kgrid.serving_identity(pod(digest="0" * 64), k3_cm) != same  # image
    assert kgrid.serving_identity(pod(runtime="rt-other"), k3_cm) != same  # overlays, launcher
    assert kgrid.serving_identity(k3_pod, configmap("3", mesh="1")) != same  # gateway
    assert kgrid.serving_identity(pod(weights="0" * 64), k3_cm) != same  # drafter weights


def test_start_record_check():
    record = start_record("plain")
    kgrid.check_start_record(record["mode"], record["verification"], "plain", models("plain")[0])
    record = start_record("k5")
    kgrid.check_start_record(record["mode"], record["verification"], "k5", models("k5")[0])
    with pytest.raises(kgrid.WindowError, match="spec_k"):
        kgrid.check_start_record(record["mode"], record["verification"], "k7", models("k5")[0])
    with pytest.raises(kgrid.WindowError, match="model_id"):
        kgrid.check_start_record(record["mode"], record["verification"], "k5", models("k7")[0])
    failed = start_record("k5", passed=False)
    with pytest.raises(kgrid.WindowError, match="verification"):
        kgrid.check_start_record(failed["mode"], failed["verification"], "k5", models("k5")[0])


def test_engine_checks_see_mode_and_flags_in_metrics():
    engine = campaign_values()["engine"]
    model = models("k3")[0]
    info = kgrid.check_engine(metrics(k=3), model, engine, "k3")
    assert info["process_start_time_seconds"] == 1000.0 and info["spec_positions"] == [0, 1, 2]
    kgrid.check_engine(metrics(), model, engine, "plain")
    kgrid.check_draft_length(metrics(k=5), model, "k5")
    kgrid.check_draft_length(metrics(), model, "plain")
    for text, mode, match in (
        (metrics(), "k3", "absent"),
        (metrics(k=3), "plain", "present"),
        (metrics(prefix="True"), "plain", "prefix"),
        (metrics(memory="0.9"), "plain", "gpu_memory"),
    ):
        with pytest.raises(kgrid.WindowError, match=match):
            kgrid.check_engine(text, model, engine, mode)
    with pytest.raises(kgrid.WindowError, match="positions"):
        kgrid.check_draft_length(metrics(k=3), model, "k5")


def test_models_check_expects_both_advertised_ids():
    ids = models("k3")
    listing = {"data": [{"id": i, "max_model_len": 32768} for i in reversed(ids)]}
    assert kgrid.check_models(listing, ids, 32768)["id"] == ids[0]
    with pytest.raises(kgrid.WindowError, match="expected only"):
        kgrid.check_models({"data": listing["data"][:1]}, ids, 32768)
    with pytest.raises(kgrid.WindowError, match="expected only"):
        kgrid.check_models(listing, models("k5"), 32768)
    with pytest.raises(kgrid.WindowError, match="max_model_len"):
        kgrid.check_models(listing, ids, 131072)


def test_cell_extra_carries_the_shared_pairing_keys_equal_across_modes():
    generator = load_module(ROOT / "experiments/k-headline/report-k-headline.py", "generator")
    campaign = campaign_values()
    extras = {}
    for window in kgrid.schedule(4)[:4]:
        pod_object, configmap_object = mode_pod(window["mode"])
        identity = kgrid.pod_identity(pod_object, "vllm")
        extras[window["mode"]] = kgrid.cell_extra(
            campaign,
            window,
            identity,
            kgrid.serving_identity(pod_object, configmap_object),
            kgrid.served_model(campaign, window["mode"]),
            "c" * 64,
            "suite",
            {"revision": "r"},
            ["GPU-2", "GPU-1"],
        )
    for key in generator.MATCH:
        assert len({e[key] for e in extras.values()}) == 1, key
    k7 = extras["k7"]
    assert k7["physical_gpu"] == "GPU-1,GPU-2" and k7["target_tensor_parallel_size"] == "4"
    assert k7["checkpoint_sha256"] == CKPT and k7["model_safetensors_sha256"] == WEIGHTS
    assert k7["deployment_id"] == "k8s-u-k7" and k7["served_model_name"] == models("k7")[0]
    assert k7["target_model"] == "swiss-ai/Apertus-v1.5-70B"
    assert json.loads(k7["speculative_config"])["num_speculative_tokens"] == 7
    assert "speculative_config" not in extras["plain"]
    assert all(isinstance(v, str) for e in extras.values() for v in e.values())


def test_duration_estimate_arithmetic():
    suite = {
        "prompts_per_slice": 32,
        "min_requests": 32,
        "requests_per_slot": 2,
        "concurrencies": [1, 8, 32, 128],
    }
    rates = kgrid.SliceRates(100.0, {1: 50.0, 8: 200.0, 32: 400.0, 128: 800.0})
    window = kgrid.window_seconds({"a": rates}, suite, per_cell_overhead=0)
    assert window["c1"] == pytest.approx(32 * 2 + 1 * 2)  # 32 requests + 1 warm-up, 2 s each
    assert window["c128"] == pytest.approx((256 + 128) * 100 / 800)
    assert window["prewarm"] == pytest.approx(2 + 2 * 100 / 800)
    assert window["total"] == pytest.approx(
        sum(window[f"c{c}"] for c in suite["concurrencies"]) + window["prewarm"]
    )


# ---------------------------------------------------------------------------
# Windows end to end against a fake engine


async def test_windows_write_the_k_headline_layout_and_reject_foreign_traffic(tmp_path):
    corpus, root, plan = tiny_campaign(tmp_path)
    # k5: chats 1-6 are the pre-warm, 7 the warm-up, 8-9 the first measured cell.
    records = await run_block(tmp_path, corpus, root, plan, foreign={"k5": {8}})
    assert all(r["status"] == "ok" for r in records), records
    arm = root / "block-1" / "dspark-k5"
    cell = arm / "a" / "a" / "c1"
    for name in (
        "metadata.json",
        "summary.json",
        "requests.jsonl",
        "guard.json",
        "metrics_before.prom",
        "metrics_after.prom",
        "metrics_timeseries.jsonl",
    ):
        assert (cell / name).exists(), name
    rejected = sorted(p.name for p in (arm / "rejected").iterdir())
    assert len(rejected) == 1 and rejected[0].startswith("a-c1-")
    assert not json.loads((arm / "rejected" / rejected[0] / "guard.json").read_text())["valid"]
    for path in root.rglob("*"):  # no prompt or answer text in the campaign tree
        if path.is_file():
            assert SECRET not in path.read_text(errors="ignore"), path
    assert not list(root.rglob("corpus.jsonl"))
    for line in (cell / "requests.jsonl").read_text().splitlines():
        request = json.loads(line)
        assert request["output"] is None and request["output_sha256"]
    metadata = json.loads((cell / "metadata.json").read_text())
    assert metadata["variant"]["num_speculative_tokens"] == 5
    assert metadata["cell"]["warmup_requests"] == 0 and metadata["extra"]["separate_warmup"] == "1"
    assert metadata["extra"]["deployment_id"] == "k8s-u-k5"
    assert metadata["extra"]["harness_revision"] == "r" * 40
    summary = json.loads((cell / "summary.json").read_text())
    assert summary["speculative_decoding"]["mean_acceptance_length"] == pytest.approx(2.5)
    plain = json.loads((root / "block-1/plain/a/a/c2/summary.json").read_text())
    assert plain["speculative_decoding"] == {"enabled": False}
    index = json.loads((root / "windows.json").read_text())
    assert [w["arm"] for w in index] == [w["arm"] for w in plan["windows"]]
    identity = json.loads(next((arm).glob("identity-*.json")).read_text())
    assert identity["configmap_spec_k"] == 5 and identity["image_digest"] == f"sha256:{DIGEST}"
    assert identity["start_record"]["verification"]["passed"] is True
    assert identity["mode_configmap"].startswith("vllm-apertus-v1p5-70b-dspark-e10-mode-")
    assert metadata["model"] == models("k5")[0]
    status = kgrid.campaign_status(root, plan, task_speed.load_suite(root / "suite.yaml"))
    assert status["complete_blocks"] == [1] and status["done"]
    for name in ("suite.yaml", "campaign.yaml", "corpus-manifest.json"):
        assert (root / name).exists()


async def test_window_refuses_wrong_mode_order_and_restart(tmp_path):
    corpus, root, plan = tiny_campaign(tmp_path)
    engine = FakeEngine("plain")
    plain_pod, plain_cm = mode_pod("plain")
    # The pod still reads the k3 ConfigMap: toggle first.
    args = window_args(tmp_path, corpus, root, 1, "plain", *mode_pod("k3"))
    with pytest.raises(kgrid.WindowError, match="toggle first"):
        await run_window(args, transport=engine.transport())
    # A later window before the planned earlier ones.
    args = window_args(tmp_path, corpus, root, 1, "k5", *mode_pod("k5"))
    with pytest.raises(kgrid.WindowError, match="earlier windows are not ok"):
        await run_window(args, transport=FakeEngine("k5").transport())
    # The pod registered on the gateway.
    args = window_args(tmp_path, corpus, root, 1, "plain", plain_pod, configmap("0", mesh="1"))
    with pytest.raises(kgrid.WindowError, match="gateway"):
        await run_window(args, transport=engine.transport())
    # The Service advertises another mode's IDs.
    args = window_args(tmp_path, corpus, root, 1, "plain", plain_pod, plain_cm)
    with pytest.raises(kgrid.WindowError, match="expected only"):
        await run_window(args, transport=FakeEngine("plain", advertised=models("k3")).transport())
    # The engine restarts mid-window: the window stops and is never ok.
    engine.restart_at = 8
    args = window_args(tmp_path, corpus, root, 1, "plain", plain_pod, plain_cm)
    with pytest.raises(kgrid.WindowError, match="restarted"):
        await run_window(args, transport=engine.transport())
    suite = task_speed.load_suite(root / "suite.yaml")
    assert kgrid.campaign_status(root, plan, suite)["windows"][0]["status"] == "incomplete"
    # A new pod for the same window is refused until the partial window is rejected.
    args = window_args(tmp_path, corpus, root, 1, "plain", pod(uid="u9", spec_k="0"), plain_cm)
    with pytest.raises(kgrid.WindowError, match="pod changed"):
        await run_window(args, transport=FakeEngine("plain").transport())


async def test_window_refuses_while_the_node_is_unconfirmed(tmp_path):
    corpus, root, _ = tiny_campaign(tmp_path)
    values = campaign_values()
    values["platform"]["pin_node"] = kgrid.PLACEHOLDER
    (tmp_path / "campaign.yaml").write_text(json.dumps(values))
    args = window_args(tmp_path, corpus, root, 1, "plain", *mode_pod("plain"))
    with pytest.raises(kgrid.WindowError, match="platform.pin_node"):
        await run_window(args, transport=FakeEngine("plain").transport())
