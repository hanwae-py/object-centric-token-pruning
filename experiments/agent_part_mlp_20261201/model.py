"""Three-head agent-view patch scorer for Goal-only priority pruning."""

import torch.nn as nn


class GoalPriorityMLP(nn.Module):
    """Predict region logits from one patch embedding."""

    HEADS = ("target", "goal", "hand")
    WRIST_HEADS = ("target", "goal")

    def __init__(self, in_dim=4096, hidden=512, dropout=0.1, heads=HEADS):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, len(heads)),
        )

    def forward(self, x):
        return self.net(x)
