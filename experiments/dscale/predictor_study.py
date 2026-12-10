"""Accepted-prefix predictors and fit-only confidence controls for the DScale study."""

import numpy as np
import torch
from dvl import DEPTH, FEATURES, loss, predictor, with_context
from torch import nn

SEEDS = (20261204, 20261205, 20261206)
VARIANTS = ("dscale", "dscale_stats", "gru", "gru_stats")
RAW_FEATURES = FEATURES - 25
EPOCHS = 20
BATCH_SIZE = 128
LEARNING_RATE = 0.001


def dcut_log_reach(X):
    """Return the original cumulative top-1 log probabilities for prefix ranking."""
    confidence = X[:, : DEPTH * 18].reshape(len(X), DEPTH, 18)
    return confidence[:, :, 16].cumsum(axis=1)


def depth_rows(X, offsets, live, variant):
    """Construct model inputs from pre-verification captures and cohort metadata."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown predictor variant {variant}")
    x = torch.as_tensor(X, dtype=torch.float32)
    live = torch.as_tensor(live, dtype=x.dtype)
    if live.ndim == 0:
        x_context = with_context(x, live)
    else:
        x_context = with_context(x, 0)
        x_context[:, RAW_FEATURES] = live
    if variant == "dscale":
        return x_context

    confidence, hidden, vocab = x.split((DEPTH * 18, DEPTH * 64, DEPTH * 32), dim=1)
    confidence = confidence.reshape(len(x), DEPTH, 18)
    statistics = []
    if variant.endswith("_stats"):
        p = confidence[:, :, 16].clamp_max(0).exp()
        entropy = confidence[:, :, 17]
        positions = torch.arange(1, DEPTH + 1, dtype=x.dtype)
        offset = torch.as_tensor(offsets, dtype=x.dtype).reshape(-1, 1).expand(len(x), DEPTH)
        statistics.append(
            torch.stack(
                (
                    p.cumsum(1) / positions,
                    p.cummin(1).values,
                    entropy.cumsum(1) / positions,
                    offset,
                ),
                dim=-1,
            )
        )
    if variant.startswith("dscale"):
        return torch.cat((x_context, statistics[0].flatten(1)), dim=1)
    context = x_context[:, RAW_FEATURES:, None].transpose(1, 2).expand(-1, DEPTH, -1)
    return torch.cat(
        (
            confidence,
            hidden.reshape(len(x), DEPTH, 64),
            vocab.reshape(len(x), DEPTH, 32),
            context,
            *statistics,
        ),
        dim=-1,
    )


class RecurrentPredictor(nn.Module):
    """One shared GRU and scalar readout evaluated at all fifteen draft depths."""

    def __init__(self, width):
        super().__init__()
        self.gru = nn.GRU(width, 64, batch_first=True)
        self.readout = nn.Linear(64, 1)

    def forward(self, x):
        state, _ = self.gru(x)
        return self.readout(state).squeeze(-1)


def model(variant, input_width):
    if variant == "gru" or variant == "gru_stats":
        return RecurrentPredictor(input_width)
    if variant == "dscale":
        return predictor()
    if variant == "dscale_stats":
        return nn.Sequential(nn.Linear(input_width, 64), nn.ReLU(), nn.Linear(64, DEPTH))
    raise ValueError(f"unknown predictor variant {variant}")


def fit_model(x, y, variant, seed):
    torch.manual_seed(seed)
    dimensions = tuple(range(x.ndim - 1))
    mean = x.mean(dimensions)
    std = x.std(dimensions, unbiased=False).clamp_min(1e-5)
    standardized = (x - mean) / std
    net = model(variant, x.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=LEARNING_RATE)
    history = []
    for _ in range(EPOCHS):
        epoch_loss = 0.0
        for batch in torch.randperm(len(x)).split(BATCH_SIZE):
            opt.zero_grad()
            value = loss(net(standardized[batch]), y[batch])
            value.backward()
            opt.step()
            epoch_loss += value.item() * len(batch)
        history.append(epoch_loss / len(x))
    if not np.isfinite(history).all():
        raise ValueError(f"nonfinite training loss for {variant} {seed}")
    return {"model": net.state_dict(), "mean": mean, "std": std}, history


def fit_confidence(log_reach, reach):
    """Fit one increasing isotonic map of log confidence pooled over fit depths."""
    logs, inverse = np.unique(log_reach.ravel(), return_inverse=True)
    counts = np.bincount(inverse)
    successes = np.bincount(inverse, weights=reach.ravel())
    blocks = []
    for index, (count, positive) in enumerate(zip(counts, successes, strict=True)):
        blocks.append((index, index + 1, count, positive))
        while len(blocks) > 1:
            left, right = blocks[-2:]
            if left[3] * right[2] <= right[3] * left[2]:
                break
            blocks[-2:] = [(left[0], right[1], left[2] + right[2], left[3] + right[3])]
    values = np.empty(len(logs))
    for start, stop, count, positive in blocks:
        values[start:stop] = positive / count
    return logs, values


def _load_model(file, variant):
    payload = torch.load(file, weights_only=True, map_location="cpu")
    net = model(variant, len(payload["mean"]))
    net.load_state_dict(payload["model"])
    return net.eval(), payload["mean"], payload["std"]


def _predict(x, fitted):
    net, mean, std = fitted
    return net((x - mean) / std).sigmoid().numpy()


class StudyScorer:
    """Load a frozen fit directory; score one cohort or pre-batched capture rows."""

    @classmethod
    def load(cls, path, *, include_archived=True):
        with np.load(path / "baselines.npz") as controls:
            empirical = controls["empirical"]
            calibration = (controls["calibration_logs"], controls["calibration_values"])
        archived = _load_model(path.parent / "archived.pt", "dscale") if include_archived else None
        fitted = {
            name: [_load_model(path / f"{name}_seed_{seed}.pt", name) for seed in SEEDS]
            for name in VARIANTS
        }
        return cls(fitted, empirical, calibration, archived)

    def __init__(self, fitted, empirical, calibration, archived):
        self.fitted = fitted
        self.empirical = empirical
        self.calibration = calibration
        self.archived = archived

    @torch.inference_mode()
    def score(self, X, offsets, live):
        """Return raw reach estimates keyed by method, with shape (rows, 15)."""
        if X.ndim != 2 or X.shape[1] != RAW_FEATURES:
            raise ValueError(f"X must be a matrix with {RAW_FEATURES} capture features")
        if np.shape(offsets) != (len(X),) or np.shape(live) not in ((), (len(X),)):
            raise ValueError("supply one offset per row and live count per cohort or row")
        log_reach = dcut_log_reach(X)
        scores = {
            "dcut": np.exp(log_reach.astype(np.float64)),
            "calibrated_confidence": np.interp(log_reach, *self.calibration),
            "empirical": np.broadcast_to(self.empirical, log_reach.shape),
        }
        for name, variants in self.fitted.items():
            x = depth_rows(X, offsets, live, name)
            estimates = [_predict(x, fitted) for fitted in variants]
            scores[name] = np.mean(estimates, axis=0, dtype=np.float64)
            scores.update(
                {
                    f"{name}_seed_{seed}": estimate
                    for seed, estimate in zip(SEEDS, estimates, strict=True)
                }
            )
            if name == "dscale" and self.archived is not None:
                scores["archived_dscale"] = _predict(x, self.archived)
        return scores
