"""Score the currently active LIBERO-Long subgoal in both camera views."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


PHASES = 3
PATCHES = 256
ROLES = 1 + 2 * PHASES  # hand, then target and destination for each phase
BUDGETS = (62, 92)


def preferred_order(task, phase_count):
    # The frozen policy consistently moves the second BDDL pot first in task 8.
    return (1, 0, 2) if task == 8 else tuple(range(phase_count))


class LongScorer(nn.Module):
    def __init__(self, input_dim=4096, hidden=128):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(input_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.task = nn.Embedding(10, hidden)
        self.view = nn.Parameter(torch.zeros(2, hidden))
        self.position = nn.Parameter(torch.zeros(PATCHES, hidden))
        self.roles = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, ROLES))
        self.progress = nn.Sequential(nn.Linear(4 * hidden + 8, hidden), nn.GELU(),
                                      nn.Dropout(.1), nn.Linear(hidden, PHASES))

    def forward(self, features, task, proprio):
        x = (self.project(features.float()) + self.task(task)[:, None, None, :] +
             self.view[None, :, None, :] + self.position[None, None, :, :])
        pool = torch.cat((x.mean(dim=2).flatten(1), x.amax(dim=2).flatten(1), proprio), dim=1)
        return self.roles(x), self.progress(pool)


class ProgressTracker:
    """Debounce completion and keep prerequisite opening complete after re-closing."""

    def __init__(self, predicates, thresholds=None, order=None):
        self.predicates = predicates
        self.thresholds = np.asarray(thresholds if thresholds is not None else [.5] * PHASES)
        self.done = np.zeros(len(predicates), dtype=bool)
        self.confirmations = np.zeros(len(predicates), dtype=int)
        self.order = tuple(range(len(predicates))) if order is None else tuple(order)

    def update(self, probabilities, *, oracle=False):
        for phase, predicate in enumerate(self.predicates):
            # Closing is a final action, even when the drawer starts closed.
            if predicate == "close" and not self.done[:phase].all():
                self.done[phase] = False
                self.confirmations[phase] = 0
                continue
            if predicate == "open" and self.done[phase]:
                continue
            score = probabilities[phase]
            if oracle:
                self.done[phase] = bool(score)
                continue
            threshold = self.thresholds[phase]
            changed = score < max(.05, threshold - .2) if self.done[phase] else score >= threshold
            self.confirmations[phase] = self.confirmations[phase] + 1 if changed else 0
            if self.confirmations[phase] >= 2:
                self.done[phase] = not self.done[phase]
                self.confirmations[phase] = 0
        return next((phase for phase in self.order if not self.done[phase]), self.order[-1])

    def next_pending(self, phase):
        return next((idx for idx in self.order[self.order.index(phase) + 1:] if not self.done[idx]), None)


def keep_mask(role_probabilities, phase, *, future_phase=None):
    """Spend the fixed budgets on the active target, destination, hand and their context."""
    hand = role_probabilities[..., 0]
    target = role_probabilities[..., 1 + 2 * phase]
    goal = role_probabilities[..., 2 + 2 * phase]
    active = torch.maximum(target, .93 * goal)
    context = F.max_pool2d(active.reshape(2, 1, 16, 16), 3, stride=1, padding=1).reshape(2, PATCHES)
    score = active + .5 * hand + .25 * context
    if future_phase is not None:
        future = role_probabilities[..., 1 + 2 * future_phase]
        score -= .22 * future * (1 - active) * (1 - hand)
    keep = torch.zeros((2, PATCHES), dtype=torch.bool, device=score.device)
    for view, budget in enumerate(BUDGETS):
        keep[view, score[view].topk(budget).indices] = True
    return keep.flatten()
