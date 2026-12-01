import json
import sys

import pytest
from platform_kgrid_fakes import HERE, load_module, run_block, tiny_campaign

HEADINGS = (
    "## Headline: best k per load",
    "## Speedup by group, k and C",
    "## Latency by group (p50, ms; geomean over slices)",
    "## Per-slice speedup",
    "## Acceptance length per slice",
    "## Windows",
    "## 70B vs 8B at the same k and C",
)


def _report(monkeypatch, *argv):
    report = load_module(HERE / "report.py", "platform_report")
    monkeypatch.setattr(sys, "argv", ["report.py", *map(str, argv)])
    report.main()


async def test_report_pairs_the_window_output_through_the_shared_generator(tmp_path, monkeypatch):
    corpus, root, plan = tiny_campaign(tmp_path)
    await run_block(tmp_path, corpus, root, plan)
    out = tmp_path / "report"
    _report(monkeypatch, "--campaign-dir", root, "--output", out)
    result = json.loads((out / "k-grid-results.json").read_text())
    assert result["ks"] == [3, 5, 7] and result["blocks"] == ["tiny-campaign/block-1"]
    for k in ("3", "5", "7"):
        cells = result["per_k"][k]
        assert len(cells["rows"]) == 4 and not cells["rejected"] and not cells["missing"]
        # Every mode's fake engine yields the same acceptance: 1 + 3 accepted / 2 drafts.
        assert all(r["acceptance_length"] == pytest.approx(2.5) for r in cells["rows"])
    text = (out / "REPORT.md").read_text()
    assert text.startswith("# 70B DSpark e10 at k = 3, 5, 7: platform speedups")
    assert "Apertus-v1.5-70B, TP4" in text and "Apertus-v1.5-8B, TP1" not in text
    for heading in HEADINGS:
        assert heading in text
    assert (out / "headline.csv").exists()
    comparison = json.loads((out / "comparison-8b.json").read_text())
    assert {r["k"] for r in comparison["rows"]} == {3, 5, 7}


async def test_report_refuses_unguarded_cells(tmp_path, monkeypatch):
    corpus, root, plan = tiny_campaign(tmp_path)
    await run_block(tmp_path, corpus, root, plan)
    guard = root / "block-1" / "dspark-k7" / "b" / "b" / "c2" / "guard.json"
    guard.unlink()
    with pytest.raises(SystemExit, match="no complete block"):
        _report(monkeypatch, "--campaign-dir", root, "--output", tmp_path / "r")
    with pytest.raises(SystemExit, match="without a valid guard"):
        _report(
            monkeypatch, "--campaign-dir", root, "--output", tmp_path / "r", "--include-incomplete"
        )


def test_dry_run_on_the_clariden_sweeps_reproduces_their_speedups(tmp_path, monkeypatch):
    """make-dry-run.py reshapes the 2026-12-01 Clariden cells into four platform blocks;
    the report's C=1 and C=32 group speedups at k3 and k7 then equal that run's."""
    builder = load_module(HERE / "make-dry-run.py", "make_dry_run")
    campaign = tmp_path / "dry-run-campaign"
    monkeypatch.setattr(sys, "argv", ["make-dry-run.py", "--output", str(campaign)])
    builder.main()
    out = tmp_path / "dry-run-report"
    _report(monkeypatch, "--campaign-dir", campaign, "--output", out)
    result = json.loads((out / "k-grid-results.json").read_text())
    assert len(result["blocks"]) == 4
    for k in ("3", "5", "7"):
        assert len(result["per_k"][k]["rows"]) == 112 and not result["per_k"][k]["rejected"]
    clariden = json.loads(
        (builder.ROOT / "results/70b/task-speed/report-20261201/results.json").read_text()
    )["groups"]
    groups = {(g["group"], g["concurrency"]): g["k"] for g in result["groups"]}
    for group in ("all", "id", "near-id", "ood-task", "ood-language"):
        for c in (1, 32):
            for k in ("3", "7"):
                expected = clariden[group]["speedup"][f"k{k}-c{c}"]
                # Only the deterministic ±2% block jitter separates the two.
                assert groups[(group, c)][k]["speedup"] == pytest.approx(expected, rel=0.01)
    text = (out / "REPORT.md").read_text()
    for heading in HEADINGS:
        assert heading in text
