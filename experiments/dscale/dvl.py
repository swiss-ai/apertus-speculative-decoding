"""DScale III-C and Figure 10, for full-width DFlash trace replay (width includes anchor)."""

import numpy as np
import torch
from budget_sweep import DEPTH as DEPTH
from budget_sweep import WIDTH as WIDTH
from budget_sweep import allocate as allocate
from budget_sweep import ranked_prefixes as ranked_prefixes
from torch import nn
from torch.nn import functional as F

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
