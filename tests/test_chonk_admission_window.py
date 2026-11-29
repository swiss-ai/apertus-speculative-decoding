import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "experiments" / "chonk-admission" / "measure.py"
SPEC = importlib.util.spec_from_file_location("chonk_admission_measure", SCRIPT)
measure = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(measure)


def test_use_full_offers_at_matching_timestamps(tmp_path):
    arm = tmp_path / "admission-k3"
    win = arm / "window"
    win.mkdir(parents=True)
    (arm / "complete-time.txt").touch()
    metadata = dict(
        offered_per_rank={i: 64 for i in range(4)},
        errors=0,
        forbidden_tokens_seen=0,
        http_200=256,
        start=100,
        finished_before_close=0,
        manifest_sha256="m",
        tokenizer_sha256="t",
    )
    (win / "summary.json").write_text(json.dumps(metadata))
    labels = (
        'block_size="1104",num_gpu_blocks="1",kv_cache_size_tokens="300000",'
        'kv_cache_memory_bytes="17179869184",enable_prefix_caching="False",'
        'cache_dtype="fp8",mamba_block_size="16384"'
    )
    (win / "before.prom").write_text(
        "".join(f'vllm:cache_config_info{{engine="{i}",{labels}}} 1.0\n' for i in range(4))
    )

    def gauges(end, counts):
        entries = []
        for i, (run, wait) in enumerate(counts):
            for key, value in zip(measure.METRICS, (run, wait, 0.9, 0), strict=True):
                entries.append(["vllm:" + key, {"engine": str(i)}, value])
        return json.dumps(dict(start=end - 0.5, end=end, gauges=entries)) + "\n"

    data = (
        gauges(101, [(5, 0)] * 4)
        + gauges(104, [(50, 14)] * 4)
        + gauges(107, [(52, 12)] * 3 + [(52, 11)])
    )
    (win / "gauges.jsonl").write_text(data + gauges(110.1, [(60, 4)] * 4))
    result = measure.measure(tmp_path, 3)
    assert result["simultaneous_running_per_node_median"] == 200
    assert result["ranks"][0]["running_range"] == [50, 52]
    assert result["ranks"][3]["full_offer_scrapes"] == 1
    assert result["ranks"][0]["running_median"] == 51
    (win / "gauges.jsonl").write_text(data + gauges(108, [(60, 5)] * 4))
    with pytest.raises(ValueError, match="exceeded"):
        measure.measure(tmp_path, 3)
