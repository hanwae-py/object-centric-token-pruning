"""Budgeted agent selection for the new part-aware MLP."""

import numpy as np


HEADS = ("target", "goal", "hand", "route", "closed_drawer_border")
V3_HEADS = ("paper_importance", *HEADS)
RESERVATIONS = (24, 18, 8, 8, 4)
BUDGET = sum(RESERVATIONS)


def select(probabilities, thresholds, *, omit=None):
    """Return the 62-patch mask. Destination and drawer-border-only patch counts are capped."""
    scores = np.asarray(probabilities)
    candidates = scores >= np.asarray(thresholds)
    enabled = [i for i, name in enumerate(HEADS) if name != omit]
    flexible = [i for i in enabled if i in (0, 2, 3)]
    capped = [i for i in enabled if i in (1, 4)]
    ranked = np.argsort(-scores, axis=0, kind="stable")
    keep = np.zeros(256, dtype=bool)
    for head in enabled:
        quota = RESERVATIONS[head]
        order = ranked[:, head]
        added = order[candidates[order, head] & ~keep[order]]
        keep[added[:quota]] = True

    # Remaining slots favor the strongest unconstrained signals. Selected patches may
    # cover multiple roles, so a patch on the route can also touch the destination.
    flex = scores[:, flexible].max(axis=1)
    flexible_roles = candidates[:, flexible].any(axis=1)
    capped_only = candidates[:, capped].any(axis=1) & ~flexible_roles
    order = np.argsort(-flex, kind="stable")
    available = order[~keep[order] & ~capped_only[order]]
    keep[available[:BUDGET - int(keep.sum())]] = True
    # In the unlikely event that almost the entire image is predicted as destination
    # or drawer border, keep fewer tokens to preserve the cap.
    return keep
