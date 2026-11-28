"""Recover page 2's last-finisher intervals from Yu's November 24 Chonk drift PDF."""

import argparse
import csv
import hashlib
import json
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from itertools import combinations, pairwise
from pathlib import Path

SOURCE_SHA = "ae08d46dae1b9bf7db698c766a9af77369380ea9e8e7d2b10f715bf36011e08e"
NUMBER = r"-?\d+(?:\.\d+)?"


def chart_rows(svg, bbox):
    words = [
        (float(w.get("xMin")), float(w.get("xMax")), float(w.get("yMin")), w.text)
        for w in ET.parse(bbox).getroot().iterfind(".//{*}word")
    ]
    paths = []
    for path in ET.parse(svg).getroot().iterfind(".//{*}path"):
        opacity = path.get("fill-opacity")
        if opacity in {"0.35", "1"}:
            points = list(map(float, re.findall(NUMBER, path.get("d", ""))))
            if points and 428 < points[1] < 570:
                paths.append((points[1], min(points[::2]), max(points[::2]), opacity))
    rows = []
    for panel, drafter in enumerate(("v0.1", "v0.2")):
        # Page-2 chart panels occupy opposite sides of x=300 pt.
        labels = [(lo, hi, y, t) for lo, hi, y, t in words if (lo >= 300) == panel]
        ticks = {
            int(t): (a + b) / 2
            for a, b, y, t in labels
            if 581 < y < 584 and t in {"0", "200", "400"}
        }
        scale = (ticks[400] - ticks[0]) / 400
        if abs((ticks[200] - ticks[0]) / scale - 200) > 0.1:
            raise ValueError("unexpected axis calibration")
        bars = sorted(p for p in paths if p[3] == "1" and (p[1] >= 300) == panel)
        if len(bars) != 8:
            raise ValueError("expected eight opaque generation segments")
        for index, (y, left, right, _) in enumerate(bars, 1):
            labels_in_row = [t for a, b, top, t in sorted(labels) if abs(y - top) < 1.0]
            number, printed, unit, _acceptance = labels_in_row
            if int(number) != index or unit != "s":
                raise ValueError(f"unexpected chart labels {labels_in_row}")
            waits = [p for p in paths if p[0] == y and (p[1] >= 300) == panel and p[3] == "0.35"]
            join = left
            gap = 0.0
            if waits:
                [(_, start, edge, _)] = waits
                gap = (left - edge) / scale
                if abs(start - ticks[0]) > 0.1 or not 4.5 < gap < 4.7:
                    raise ValueError("unexpected separator on the waiting segment")
                join = (edge + left) / 2
            first = (join - ticks[0]) / scale
            total = (right - ticks[0]) / scale
            if abs(total - int(printed)) > 1.1 or first < -0.1:
                raise ValueError("bar and printed time disagree")
            if index == 7:
                ref = {"v0.1": (70, 349), "v0.2": (230, 182)}[drafter]
                if (round(first), round(total - first)) != ref:
                    raise ValueError("segment widths differ from the narrative's round 7 example")
            rows.append(
                dict(
                    drafter=drafter,
                    round=index,
                    printed_total_s=int(printed),
                    chart_start_s=round(max(0, first)),
                    chart_after_start_s=round(total - first),
                    chart_end_s=round(total, 2),
                    separator_width_s=round(gap, 2),
                )
            )
    return rows


def limits(rows):
    def threshold(row, fraction):
        return row["printed_total_s"] - fraction * row["chart_start_s"]

    def latest(fraction):
        return max(rows, key=lambda r: threshold(r, fraction))

    baseline = latest(0)["printed_total_s"]
    samples = []
    for f in (0, 0.25, 0.5, 1):
        r = latest(f)
        floor = threshold(r, f)
        samples.append(
            dict(
                relief_fraction=f,
                limiting_observed_round=r["round"],
                seconds_floor=floor,
                savings_ceiling_s=baseline - floor,
                savings_ceiling_pct=round(100 * (1 - floor / baseline), 2),
            )
        )
    # Intersections of two T_i - f*W_i lines partition all possible changes of leader.
    crossings = {0.0, 1.0}
    for a, b in combinations(rows, 2):
        slope = a["chart_start_s"] - b["chart_start_s"]
        if slope:
            f = (a["printed_total_s"] - b["printed_total_s"]) / slope
            if 0 < f < 1:
                crossings.add(f)
    leaders = []
    for left, right in pairwise(sorted(crossings)):
        leader = latest((left + right) / 2)["round"]
        if not leaders or leaders[-1]["round"] != leader:
            leaders.append(dict(from_relief_fraction=round(left, 5), round=leader))
    worst = latest(0)
    other_max = max(r["printed_total_s"] for r in rows if r != worst)
    only_worst = max(other_max, threshold(worst, 1))
    return dict(
        samples=samples,
        limiting_rounds=leaders,
        next_slowest_round_s=other_max,
        only_worst_round_full_relief_floor_s=only_worst,
        only_worst_round_savings_ceiling_pct=round(100 * (1 - only_worst / baseline), 2),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pdf", type=Path)
    p.add_argument("new_output", type=Path)
    args = p.parse_args()
    if hashlib.sha256(args.pdf.read_bytes()).hexdigest() != SOURCE_SHA:
        p.error("expected the original Nov 24 PDF")
    with tempfile.TemporaryDirectory() as tmp:
        svg, bbox = (Path(tmp) / name for name in ("chart.svg", "text.xhtml"))
        subprocess.run(["pdftocairo", "-f", "2", "-l", "2", "-svg", args.pdf, svg], check=True)
        subprocess.run(["pdftotext", "-f", "2", "-l", "2", "-bbox", args.pdf, bbox], check=True)
        rows = chart_rows(svg, bbox)
    result = {d: limits([r for r in rows if r["drafter"] == d]) for d in ("v0.1", "v0.2")}
    args.new_output.mkdir(parents=True)
    with (args.new_output / "last-finishers.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.new_output / "scenario.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
