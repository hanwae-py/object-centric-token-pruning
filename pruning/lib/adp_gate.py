"""
EXACT port of VLA-ADP's dynamic prune/keep controller (_OnlineStrategyController) with the
params from cfg_*_30.json:
  decision_method="adjacent", adjacent_variant="extrema", window=3, lookback=2,
  delta_method="net", initial_state=0, adjacent_last_state=False.

Per action chunk (= one window): observe the eef position at chunk start and after every
executed action; on chunk close, net delta d = ||pos_last - pos_first||. Decide the NEXT
chunk's state from d vs the max/min of the previous (window-1) chunk deltas:
  d >= max(prev)  -> state 1 (PRUNE)
  d <  min(prev)  -> state 0 (KEEP ALL)
  else            -> state 1  (adjacent_last_state=False)
Before enough history (len < window), use initial_state. state applies to the chunk decided
at the PREVIOUS window's close (first chunk uses initial_state).

Streak cap (2026-09-08): VLA-ADP's PruneV2GenerateConfig defaults
limit_consecutive_pruned_enabled=True, limit_max_consecutive_pruned=3, and none of the
cfg_*.json files override it -> the real ADP gate forces a KEEP-ALL chunk after 3
consecutive PRUNE chunks. Enable with limit_consecutive_pruned=True to match. Default is
False to preserve the behaviour of the existing gated "Ours" runs (which ran without it).
"""

# --- path bootstrap (auto-added during reorg): make pruning/ subfolders importable ---
import os as _os, sys as _sys
_PRUNE = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # .../pruning
for _d in ("lib", "eval", "video", "mlp", "analysis", "viz", "bench"):
    _p = _os.path.join(_PRUNE, _d)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
# --- end path bootstrap ---

import numpy as np


class AdpGate:
    def __init__(self, window=3, initial_state=0, adjacent_last_state=False,
                 limit_consecutive_pruned=False, max_consecutive_pruned=3):
        self.window = max(3, int(window))
        self.initial_state = int(initial_state)
        self.adjacent_last_state = bool(adjacent_last_state)
        self.limit_consecutive_pruned = bool(limit_consecutive_pruned)
        self.max_consecutive_pruned = int(max_consecutive_pruned)
        self.curr_state = int(initial_state)
        self.ones_streak = 1 if (self.initial_state == 1 and self.limit_consecutive_pruned) else 0
        self.pos_list = []
        self._history_d = []

    def state(self):
        return int(self.curr_state)

    def observe(self, eef_pos):
        self.pos_list.append(np.asarray(eef_pos, dtype=np.float64))

    def _net_delta(self):
        if len(self.pos_list) <= 1:
            return 0.0
        return float(np.linalg.norm(self.pos_list[-1] - self.pos_list[0]))

    def close_and_decide(self):
        d = self._net_delta()
        Lw = self.window
        self._history_d.append(d)
        if len(self._history_d) < Lw:
            ns = self.initial_state
        else:
            prev = self._history_d[-(Lw - 1) - 1:-1]                 # previous Lw-1 deltas
            if len(prev) == 0:
                ns = self.initial_state
            else:
                up_thr, dn_thr = max(prev), min(prev)
                if d >= up_thr:
                    ns = 1
                elif d < dn_thr:
                    ns = 0
                else:
                    ns = self.curr_state if self.adjacent_last_state else 1
        ns = int(ns)
        if self.limit_consecutive_pruned:                        # exact VLA-ADP streak cap
            if ns == 1:
                if self.ones_streak >= self.max_consecutive_pruned:
                    ns, self.ones_streak = 0, 0
                else:
                    self.ones_streak += 1
            else:
                self.ones_streak = 0
        self.curr_state = ns
        self.pos_list.clear()
