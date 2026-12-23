"""Paired BFCL accuracy and deployment-level uncertainty for tool qualification."""

import math
import statistics
from collections import Counter, defaultdict

from apertus_bench.stats import distribution

SIMPLE = ("simple_python", "simple_java", "simple_javascript")
REST = ("multiple", "parallel", "parallel_multiple")
LIVE = ("live_simple", "live_multiple", "live_parallel", "live_parallel_multiple")
MULTI = (
    "multi_turn_base",
    "multi_turn_miss_func",
    "multi_turn_miss_param",
    "multi_turn_long_context",
)
EXTRA = ("irrelevance", "live_irrelevance", "live_relevance")
NAMES = (
    "plain-k0",
    "plain-restart-k0",
    "think-on-k3",
    "think-on-k7",
    "think-off-k3",
    "think-off-k7",
)
TAIL = ("ttft_ms", "tpot_ms", "e2e_ms")


def performance_interval(ratios):
    """Two-sided paired log-t interval. Eight allocation-level ratios only."""
    if len(ratios) != 8 or any(r <= 0 or not math.isfinite(r) for r in ratios):
        raise ValueError("expected eight finite positive block ratios")
    x = [math.log(r) for r in ratios]
    delta = 2.364624251 * statistics.stdev(x) / math.sqrt(8)
    center = statistics.mean(x)
    return dict(
        ratio=math.exp(center),
        lower=math.exp(center - delta),
        upper=math.exp(center + delta),
        blocks=ratios,
    )


def accuracy(samples, seed=1134, draws=10000):
    """One common set of task draws for every arm and control, grouped by scenario."""
    import numpy as np

    by_category = defaultdict(list)
    for row in samples[NAMES[0]]:
        by_category[row["category"]].append(row["id"])
    if set(by_category) != set(SIMPLE + REST + LIVE + MULTI + EXTRA):
        raise ValueError("expected all v3 categories")
    table = {name: {r["id"]: int(r["correct"]) for r in samples[name]} for name in NAMES}
    expected = {i for ids in by_category.values() for i in ids}
    if len(expected) != 4441 or any(
        len(samples[a]) != 4441 or table[a].keys() != expected for a in NAMES
    ):
        raise ValueError("incomplete or unpaired official results")
    rng = np.random.default_rng(seed)

    def matrix(cat):
        return np.array([[table[a][key] for a in NAMES] for key in sorted(by_category[cat])])

    # Match the evaluator's v3 group columns. The 3 relevance categories are
    # diagnostic only. Within live, keep every category's observed size fixed.
    strata = [(matrix(cat), 1 / 36) for cat in SIMPLE] + [(matrix(cat), 1 / 12) for cat in REST]
    total = sum(len(by_category[c]) for c in LIVE)
    strata.extend((matrix(c), len(by_category[c]) / (3 * total)) for c in LIVE)
    for cat in MULTI:
        if set(by_category[cat]) != {f"{cat}_{i}" for i in range(200)}:
            raise ValueError("multi-turn IDs do not share the 200 scenario indices")
    strata.append((sum(matrix(c) for c in MULTI) / 4, 1 / 3))
    estimates = np.zeros((draws, len(NAMES)))
    observed = np.zeros(len(NAMES))
    for values, weight in strata:
        observed += values.mean(axis=0) * weight
        # Resample counts of identical paired outcome vectors, including the
        # four-variant scenario average. Equivalent to sampling IDs with replacement.
        unique, counts = np.unique(values, axis=0, return_counts=True)
        n = len(values)
        estimates += (rng.multinomial(n, counts / n, size=draws) @ unique) * (weight / n)
    comparisons = {}
    for i, a in enumerate(NAMES):
        comparisons[a] = {}
        for j, b in enumerate(NAMES):
            if a == b:
                continue
            lower = float(np.quantile(estimates[:, i] - estimates[:, j], 0.05))
            comparisons[a][b] = dict(
                delta=float(observed[i] - observed[j]),
                lower=lower,
                passes=lower > -0.02,
                upper=float(np.quantile(estimates[:, i] - estimates[:, j], 0.95)),
            )
    return dict(
        scores=dict(zip(NAMES, observed.tolist(), strict=True)),
        comparisons=comparisons,
        draws=draws,
        seed=seed,
    )


def resources(stats):
    counters = [s["counters"] for s in stats]
    drafts = sum(c.get("drafts", 0) for c in counters)
    accepted = sum(c.get("accepted_tokens", 0) for c in counters)
    positions = [c.get("acceptance_rate_per_position", {}) for c in counters]
    return dict(
        drafts=drafts,
        accepted_tokens=accepted,
        draft_tokens=sum(c.get("draft_tokens", 0) for c in counters),
        acceptance_length=1 + accepted / drafts if drafts else None,
        acceptance_per_position={
            p: sum(
                (r.get(p) or 0) * c.get("drafts", 0)
                for c, r in zip(counters, positions, strict=True)
            )
            / drafts
            for p in positions[0]
        }
        if drafts
        else {},
        gpu_used_mib=distribution(s["gpu_used_mib"] for s in stats),
        peak_kv_fraction=max(
            (
                (s["load"].get("kv_cache_usage") or {}).get("max")
                for s in stats
                if s["load"].get("kv_cache_usage")
            ),
            default=None,
        ),
        kv_cache_tokens=distribution(
            s["load"]["kv_cache_size_tokens"]
            for s in stats
            if s["load"].get("kv_cache_size_tokens")
        ),
        preemptions=[s["load"].get("preemptions") for s in stats],
        parser_exceptions=sum(sum(s["parser_exceptions"].values()) for s in stats),
    )


def request_failures(rows):
    http = Counter()
    timeouts = other = 0
    for row in rows:
        status = row["status"]
        if status is not None and 400 <= status < 600:
            http[str(status)] += 1
        elif "timeout" in (row.get("error") or "").lower():
            timeouts += 1
        elif status is None:
            other += 1
    return dict(http_errors=http, timeouts=timeouts, other_no_response=other)


def pool_shards(rows, stats):
    if (
        len(stats) != 4
        or sum(s["n"] for s in stats) != len(rows)
        or (len(rows) != 2501 or len({r["id"] for r in rows}) != 2501)
    ):
        raise ValueError("expected a complete, non-overlapping four-GPU pass")
    duration = sum(s["seconds"] for s in stats)
    total = sum(r["credited"] for r in rows)
    if total != sum(s["correct_calls"] for s in stats):
        raise ValueError("inconsistent checker credits")
    ok = [r for r in rows if r["success"]]
    return dict(
        resources=resources(stats),
        transport=len(ok) / len(rows),
        **request_failures(rows),
        empty_call_finishes=sum(r["finish"] == "tool_calls" and not r["calls"] for r in rows),
        credit=total,
        seconds=duration,
        correct_calls_s=total / duration,
        requests_s=len(rows) / duration,
        tokens_s=sum(s["output_tokens"] for s in stats) / duration,
        reliable=all(s["reliable"] for s in stats),
        missing=sum(not r["calls"] for r in rows),
        malformed=sum(r["malformed"] for r in rows),
        unparsed_marker=sum(r["unparsed_marker"] for r in rows),
        truncated=sum(r["finish"] == "length" for r in rows),
        correct_ms=distribution(r["e2e_ms"] for r in rows if r["credited"]),
        **{
            m: distribution(r[m] for r in ok if r[m] is not None)
            for m in (*TAIL, "prompt_tokens", "completion_tokens")
        },
    )


def compare(blocks, a, b):
    def ratios(metric):
        return [metric(block[a]) / metric(block[b]) for block in blocks]

    result = performance_interval(ratios(lambda s: s["correct_calls_s"]))
    result["p95_ratios"] = {
        m: statistics.geometric_mean(ratios(lambda s, m=m: s[m]["p95"])) for m in TAIL
    }
    result["tail_pass"] = max(result["p95_ratios"].values()) <= 1.10
    return result


def verdict(primary, general_pass, specialist_pass, correctness_explained):
    if not correctness_explained:
        return "hold"
    if primary["ratio"] >= 1.10 and primary["lower"] > 1 and specialist_pass:
        return "specialist"
    if primary["upper"] < 1.10 and general_pass:
        return "general"
    return "inconclusive"
