"""Prompt-paired inference for the accepted-length and verification-budget study."""

import numpy as np

DEPTH = 15
DRAWS = 2000
SEED = 20261210


def prediction_rows(scores, labels):
    """Return per-step sufficient statistics, with depth on the final axis."""
    y = np.asarray(labels)
    if y.ndim != 1 or not np.issubdtype(y.dtype, np.integer) or ((y < 0) | (y > DEPTH)).any():
        raise ValueError("expected integer full-width labels in [0, 15]")
    reached = np.arange(DEPTH) < y[:, None]
    rows = {"steps": np.ones(len(y)), "full_drafts": y, "observed_depth": reached}
    for name, raw in scores.items():
        raw = np.asarray(raw)
        if raw.shape != reached.shape or not np.all((raw >= 0) & (raw <= 1)):
            raise ValueError(f"invalid reach probabilities from {name}")
        q = np.minimum.accumulate(raw, axis=1).astype(np.float64)
        error = np.floor(0.5 + q.sum(1)) - y
        rows[f"{name}/exact"] = error == 0
        rows[f"{name}/mae"] = abs(error)
        rows[f"{name}/brier"] = ((q - reached) ** 2).mean(1)
        rows[f"{name}/predicted_depth"] = q
    return rows


def bootstrap_weights(workloads):
    """One shared matrix of prompt multiplicities, stratified by workload."""
    workloads = np.asarray(workloads)
    rng = np.random.default_rng(SEED)
    weights = np.zeros((DRAWS + 1, len(workloads)))
    weights[0] = 1  # Observed statistic is aggregated by precisely the same code.
    for w in sorted(set(workloads)):
        ids = np.flatnonzero(workloads == w)
        weights[1:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=DRAWS)
    return weights


def estimate(samples):
    a = np.asarray(samples)
    if not np.isfinite(a[0]).all():
        return None
    # A very small sample can draw only zero-acceptance prompts.
    valid = np.isfinite(a.reshape(len(a), -1)).all(1)
    low, high = np.quantile(a[1:][valid[1:]], [0.025, 0.975], axis=0)
    return {"value": a[0].tolist(), "low": low.tolist(), "high": high.tolist()}


def smallest_matching_budget(committed, reference):
    eligible = np.flatnonzero(np.asarray(committed) >= reference)
    return int(eligible[0] + 1) if len(eligible) else None


def summarize(prompt_rows, comparisons, frozen=None):
    """Summarize prompt totals, including ratios of paired sums in each bootstrap draw."""
    if not prompt_rows:
        return {"eligible_prompts": 0, "steps": 0}
    weights = bootstrap_weights([w for w, _ in prompt_rows])
    rows = list(prompt_rows.values())
    sums = {k: weights @ np.stack([r[k] for r in rows]) for k in rows[0]}
    n = sums["steps"]
    full = sums["full_drafts"]
    result = {
        "eligible_prompts": len(rows),
        "steps": int(n[0]),
        "full_drafts": int(full[0]),
        "observed_reach_by_depth": estimate(sums["observed_depth"] / n[:, None]),
        "predictions": {},
        "allocation": {},
        "paired": {},
    }
    for key in sums:
        if not key.endswith("/exact"):
            continue
        name = key.split("/")[0]
        result["predictions"][name] = {
            m: estimate(sums[f"{name}/{m}"] / n) for m in ("exact", "mae", "brier")
        }
        result["predictions"][name]["predicted_reach_by_depth"] = estimate(
            sums[f"{name}/predicted_depth"] / n[:, None]
        )
    ref = sums["dcut/kept"][:, 7] + n
    for key, kept in sums.items():
        if not key.endswith("/kept"):
            continue
        name = key.split("/")[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            retention = kept / full[:, None]
        progress = kept / n[:, None] + 1
        result["allocation"][name] = {
            "kept": kept[0].astype(int).tolist(),
            "retention": estimate(retention),
            "committed_per_step": estimate(progress),
            "gain_over_dcut_at_eight": estimate((kept[:, 7] + n) / ref - 1),
            "smallest_budget_matching_dcut_eight": smallest_matching_budget(kept[0], ref[0] - n[0]),
        }
    for method, reference in comparisons:
        if f"{method}/exact" not in sums or f"{reference}/exact" not in sums:
            continue
        result["paired"][f"{method} minus {reference}"] = {
            metric: estimate((sums[f"{method}/{metric}"] - sums[f"{reference}/{metric}"]) / n)
            for metric in ("exact", "mae", "brier")
        }
        result["paired"][f"{method} minus {reference}"]["committed_per_step"] = estimate(
            (sums[f"{method}/kept"] - sums[f"{reference}/kept"]) / n[:, None]
        )
    if frozen:
        name, budget = frozen
        result["development_choice"] = {
            "method": name,
            "budget": budget,
            "gain_over_dcut_eight": estimate((sums[f"{name}/kept"][:, budget - 1] + n) / ref - 1),
        }
    return result
