"""DScale III-C and Figure 10, for full-width DFlash trace replay (width includes anchor)."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DEPTH = 15
WIDTH = DEPTH + 1
FEATURES = DEPTH * (18 + 64 + 32) + 25


def draft_features(logits, hidden, hidden_projection, vocab_projection):
    """Input shape (anchors, 15, vocab or hidden width), before verification."""
    logits = logits.float()
    top = logits.topk(16).values
    logp = F.log_softmax(logits, dim=-1)
    entropy = -(logp.exp() * logp).sum(-1, keepdim=True)
    confidence = torch.cat(
        (
            top[..., :1],
            top[..., :1] - top[..., 1:],
            top[..., :1] - logits.logsumexp(-1, True),
            entropy,
        ),
        dim=-1,
    )
    h = hidden.float() @ hidden_projection
    v = (logits - logits.mean(-1, keepdim=True)) @ vocab_projection
    return torch.cat([a.flatten(1) for a in (confidence, h, v)], dim=1)


def with_context(features, live):
    context = features.new_zeros((features.shape[0], 25))
    context[:, 0] = live
    context[:, 3] = 1
    return torch.cat((features, context), dim=1)


def predictor():
    return nn.Sequential(nn.Linear(FEATURES, 64), nn.ReLU(), nn.Linear(64, DEPTH))


def loss(logits, counts):
    target = torch.arange(DEPTH, device=logits.device) < counts[:, None]
    bce = F.binary_cross_entropy_with_logits(logits, target.float())
    return bce + 0.02 * F.mse_loss(logits.sigmoid().sum(1), counts.float())


def allocate(scores, slots):
    """Paper's one-direction budget adjustment. The rounded seed includes the anchor."""
    q = np.minimum.accumulate(scores, axis=1)
    n, depth = q.shape
    if not n <= slots <= n * (depth + 1) or not np.isfinite(q).all():
        raise ValueError("invalid budget or prefix probabilities")
    seed = np.floor(q.sum(1) + 0.5).astype(int).clip(1, depth + 1)
    widths = seed.copy()
    delta = slots - int(widths.sum())
    for _ in range(abs(delta)):
        if delta > 0:
            rows = np.flatnonzero(widths <= depth)
            i = rows[q[rows, widths[rows] - 1].argmax()]
            widths[i] += 1
        else:
            rows = np.flatnonzero(widths > 1)
            i = rows[q[rows, widths[rows] - 2].argmin()]
            widths[i] -= 1
    return seed, widths


def ranked_prefixes(q, candidates):
    # Stable ties take shallower positions of a request before its deeper ones.
    order = np.argsort(-q.ravel(), kind="stable")[:candidates]
    return np.bincount(order // q.shape[1], minlength=len(q))


def dcut_acceptance(features, counts, slots_per_request=8):
    # Greedy D-cut ranks by the product of the top-1 draft probabilities.
    # Log products preserve ordering even for very unlikely long prefixes.
    top_logp = features[:, : DEPTH * 18].reshape(-1, DEPTH, 18)[:, :, 16]
    widths = ranked_prefixes(top_logp.cumsum(axis=1), (slots_per_request - 1) * len(counts))
    return int(np.minimum(widths, counts).sum())


def outcomes(probabilities, counts, slots_per_request=8):
    """One cohort, one total budget. Return counts so pooling weights tokens correctly."""
    n = len(counts)
    budget = slots_per_request * n
    seed, adjusted = allocate(probabilities, budget)
    candidates = budget - n
    # Unrestricted score ranking removes the paper's one-direction seed constraint.
    q = np.minimum.accumulate(probabilities, axis=1)
    ranked = ranked_prefixes(q, candidates)
    return {
        "steps": n,
        "full": int(np.sum(counts)),
        "budget": budget,
        "seed_slots": int(seed.sum()),
        "seed": int(np.minimum(seed - 1, counts).sum()),
        "uniform": int(np.minimum(slots_per_request - 1, counts).sum()),
        "dvl": int(np.minimum(adjusted - 1, counts).sum()),
        "ranked": int(np.minimum(ranked, counts).sum()),
        "oracle": min(candidates, int(np.sum(counts))),
    }
