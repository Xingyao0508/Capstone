"""Expected promotion cost, measurement holdout, and the constrained MILP allocator."""
import math

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, lil_matrix

from .config import (ACTIONS, BUDGET, HOLDOUT_SHARE, MAX_OFFER_SHARE,
                     MAX_PCT20_SHARE_OF_OFFERS, SEED)


class SegmentCost:
    """Expected promo cost per customer x action = mean realized promo_cost_14d of
    exploration rows with that action in the same segment cell (cost is incurred
    only when the offer is redeemed, so this already folds in the redemption rate).
    """

    def __init__(self, segments=("is_member", "zone_group")):
        self.segments = list(segments)

    def fit(self, X, t, cost):
        key = X[self.segments].astype(str).agg("|".join, axis=1)
        df = pd.DataFrame({"key": key.to_numpy(), "t": t, "c": cost})
        self.cell_ = df.groupby(["key", "t"]).c.mean().to_dict()
        self.action_ = df.groupby("t").c.mean().to_dict()
        return self

    def predict(self, X):
        key = X[self.segments].astype(str).agg("|".join, axis=1).to_numpy()
        out = np.zeros((len(X), 4))
        for a in (1, 2, 3):
            out[:, a] = [self.cell_.get((k, a), self.action_[a]) for k in key]
        return out


def stratified_holdout(X, share=HOLDOUT_SHARE, strata=("is_member", "zone_group"), seed=SEED):
    """Reserve ceil(share * n) customers as NO_OFFER controls, sampled at random
    within each segment stratum (proportional allocation), before any optimization.
    Returns a boolean mask."""
    rng = np.random.default_rng(seed)
    n_total = math.ceil(share * len(X))
    key = X[list(strata)].astype(str).agg("|".join, axis=1).to_numpy()
    mask = np.zeros(len(X), bool)
    groups = {k: np.where(key == k)[0] for k in np.unique(key)}
    # largest-remainder rounding so the total is exactly n_total
    quotas = {k: share * len(v) for k, v in groups.items()}
    alloc = {k: int(np.floor(q)) for k, q in quotas.items()}
    for k in sorted(quotas, key=lambda k: quotas[k] - alloc[k], reverse=True)[: n_total - sum(alloc.values())]:
        alloc[k] += 1
    for k, idx in groups.items():
        mask[rng.choice(idx, alloc[k], replace=False)] = True
    return mask


def allocate(effects, costs, holdout=None, budget=BUDGET, max_offer_share=MAX_OFFER_SHARE,
             max_pct20_share=MAX_PCT20_SHARE_OF_OFFERS, n_reference=None, seed=SEED):
    """Maximize total predicted incremental NCM subject to the official constraints.

    effects, costs: (n, 4); effect -inf = action not allowed.
    Offer cap = floor(max_offer_share * n). Budget is scaled by n / n_reference when a
    backtest population differs in size from the July population.
    A tiny random jitter breaks exact ties (segment models give many) at random.
    Returns int array of action indices.
    """
    n = len(effects)
    eff = np.asarray(effects, float).copy()
    allowed = np.isfinite(eff)
    eff[~allowed] = 0.0
    eff[:, 1:] += np.random.default_rng(seed).uniform(0, 1e-6, size=(n, 3))
    eff[:, 0] = 0.0
    cost = np.asarray(costs, float)
    if n_reference:
        budget = budget * n / n_reference
    nv = n * 4
    c = -eff.ravel()
    ub = allowed.ravel().astype(float)
    ub[0::4] = 1.0
    lb = np.zeros(nv)
    if holdout is not None:
        h = np.where(holdout)[0]
        ub[(h[:, None] * 4 + np.arange(1, 4)).ravel()] = 0.0
    A = lil_matrix((n + 3, nv))
    for i in range(n):
        A[i, i * 4:(i + 1) * 4] = 1.0
    offers = np.zeros(nv); offers[np.arange(nv) % 4 != 0] = 1.0
    pct20 = np.zeros(nv); pct20[2::4] = 1.0
    A[n] = cost.ravel()
    A[n + 1] = offers
    A[n + 2] = pct20 - max_pct20_share * offers
    lo = np.r_[np.ones(n), -np.inf, -np.inf, -np.inf]
    hi = np.r_[np.ones(n), budget, math.floor(max_offer_share * n), 0.0]
    res = milp(c, constraints=LinearConstraint(csr_matrix(A), lo, hi), integrality=np.ones(nv),
               bounds=Bounds(lb, ub), options={"disp": False, "mip_rel_gap": 0})
    if res.status != 0:
        raise RuntimeError(f"MILP not solved to optimality: {res.message}")
    return np.round(res.x).reshape(n, 4).argmax(1)


def check_constraints(actions, costs, holdout, n_reference=None, budget=BUDGET):
    n = len(actions)
    if n_reference:
        budget = budget * n / n_reference
    offered = actions > 0
    spend = costs[np.arange(n), actions].sum()
    checks = {
        "one_valid_action_each": bool(np.isin(actions, [0, 1, 2, 3]).all()),
        "spend_within_budget": bool(spend <= budget + 1e-6),
        "offer_share_<=_60pct": bool(offered.sum() <= math.floor(MAX_OFFER_SHARE * n)),
        "pct20_<=_15pct_of_offers": bool((actions == 2).sum() <= MAX_PCT20_SHARE_OF_OFFERS * max(offered.sum(), 1) + 1e-9),
        "holdout_all_no_offer": bool(holdout is None or (actions[holdout] == 0).all()),
        "holdout_>=_5pct": bool(holdout is None or holdout.sum() >= math.ceil(HOLDOUT_SHARE * n)),
    }
    return checks, float(spend)
