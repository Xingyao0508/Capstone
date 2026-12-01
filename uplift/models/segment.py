"""Segment-level uplift model with shrinkage (the recommended model).

For every segment cell c (is_member x zone_group) and action a, estimate
    raw[c, a] = mean NCM(cell c, action a) - mean NCM(cell c, NO_OFFER)
from randomized exploration rows, then shrink toward the pooled average effect:
    effect[c, a] = w * raw[c, a] + (1 - w) * ATE[a],   w = n / (n + k)
where n is the smaller of the two arm sizes in the cell and k is a pseudo-count.
Randomization makes each raw difference an unbiased estimate of that cell's
effect; shrinkage trades a little bias for much less variance in small cells.

Actions outside `allowed_actions` get effect -inf -> never chosen.
"""
import numpy as np
import pandas as pd

from ..config import SEGMENT_COLUMNS, SHRINKAGE_PSEUDO_COUNT
from .base import UpliftModel


class SegmentUplift(UpliftModel):
    def __init__(self, segments=SEGMENT_COLUMNS, k=SHRINKAGE_PSEUDO_COUNT,
                 allowed_actions=(1, 2, 3), name=None):
        self.segments, self.k, self.allowed = list(segments), k, set(allowed_actions)
        self.name = name or f"Segment[{'x'.join(self.segments)}]"

    def _key(self, X):
        return X[self.segments].astype(str).agg("|".join, axis=1).to_numpy()

    def fit(self, X, t, y):
        t, y = np.asarray(t), np.asarray(y, float)
        key = self._key(X)
        self.ate_ = np.array([y[t == a].mean() - y[t == 0].mean() for a in range(4)])
        rows = []
        for c in np.unique(key):
            m = key == c
            for a in (1, 2, 3):
                n_a, n_0 = int((m & (t == a)).sum()), int((m & (t == 0)).sum())
                n = min(n_a, n_0)
                raw = y[m & (t == a)].mean() - y[m & (t == 0)].mean() if n else np.nan
                w = n / (n + self.k) if n else 0.0
                est = w * raw + (1 - w) * self.ate_[a] if n else self.ate_[a]
                se = np.sqrt(y[m & (t == a)].var(ddof=1) / n_a + y[m & (t == 0)].var(ddof=1) / n_0) if n > 1 else np.nan
                rows.append(dict(cell=c, action=a, n_treated=n_a, n_control=n_0,
                                 raw_effect=raw, se=se, weight=w, effect=est))
        self.table_ = pd.DataFrame(rows)
        self.lookup_ = {(r.cell, r.action): r.effect for r in self.table_.itertuples()}
        return self

    def predict_effects(self, X):
        key = self._key(X)
        out = np.zeros((len(X), 4))
        for a in (1, 2, 3):
            if a not in self.allowed:
                out[:, a] = -np.inf
                continue
            out[:, a] = [self.lookup_.get((c, a), self.ate_[a]) for c in key]
        safe = np.where(np.isfinite(out), out, 0.0)
        self._check(safe, len(X))
        return out


class ConstantATE(UpliftModel):
    """Everyone gets the same pooled average effect (no personalization)."""
    name = "Constant_ATE"

    def __init__(self, allowed_actions=(1, 2, 3), name=None):
        self.allowed = set(allowed_actions)
        self.name = name or self.name

    def fit(self, X, t, y):
        t, y = np.asarray(t), np.asarray(y, float)
        self.ate_ = np.array([y[t == a].mean() - y[t == 0].mean() for a in range(4)])
        return self

    def predict_effects(self, X):
        out = np.tile(self.ate_, (len(X), 1))
        for a in (1, 2, 3):
            if a not in self.allowed:
                out[:, a] = -np.inf
        return out
