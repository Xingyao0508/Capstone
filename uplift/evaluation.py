"""Historical policy evaluation on randomized exploration rows.

A policy is an (n, 4) matrix pi[i, a] = probability customer i gets action a
(deterministic policies are one-hot; 'random 60% FREE_SHIP' is 0.6/0.4, which
scores its exact expected value instead of one lucky or unlucky draw).

Doubly robust value of pi minus all-NO_OFFER, per customer:
    s_i = sum_a pi[i,a] * (mu[i,a] + 1{t_i=a}/p_a * (y_i - mu[i,a]))
          - (mu[i,0] + 1{t_i=0}/p_0 * (y_i - mu[i,0]))
p_a = share of action a in that campaign's exploration rows (randomized, known
design); mu = per-action outcome model fitted on EARLIER campaigns only, so it
cannot leak test outcomes. With randomization the estimate is unbiased whatever mu is;
mu only reduces variance.
"""
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from .config import BOOTSTRAP_DRAWS, SEED
from .models.meta import preprocessor


def nuisance_outcomes(train, test, num, cat):
    """The team's reference DR nuisance: one depth-1 XGBoost per action."""
    mu = []
    for a in range(4):
        tr = train[train.t == a]
        pipe = Pipeline([("pre", preprocessor(num, cat)),
                         ("xgb", XGBRegressor(n_estimators=100, max_depth=1, learning_rate=0.03,
                                              min_child_weight=10, subsample=0.8, colsample_bytree=0.8,
                                              reg_lambda=5, tree_method="hist", random_state=42, n_jobs=2))])
        mu.append(pipe.fit(tr[num + cat], tr.ncm_14d).predict(test[num + cat]))
    return np.column_stack(mu)


def one_hot(actions):
    return np.eye(4)[np.asarray(actions, int)]


def dr_scores(pi, y, t, mu):
    n = len(y)
    p = np.bincount(t, minlength=4) / n
    ipw = np.zeros((n, 4))
    ipw[np.arange(n), t] = (y - mu[np.arange(n), t]) / p[t]
    q = mu + ipw                      # DR pseudo-outcome for every action
    return (pi * q).sum(axis=1) - q[:, 0]


def cluster_bootstrap(scores_by_policy, customers, reference, draws=BOOTSTRAP_DRAWS, seed=SEED):
    """Customer-cluster bootstrap of pooled means and paired differences vs `reference`."""
    codes, uniq = pd.factorize(pd.Series(customers))
    k = len(uniq)
    W = np.random.default_rng(seed).multinomial(k, np.full(k, 1 / k), size=draws)[:, codes]
    denom = W.sum(axis=1)
    ref = scores_by_policy[reference]
    rows = []
    for name, s in scores_by_policy.items():
        b = (W * s).sum(axis=1) / denom
        d = (W * (s - ref)).sum(axis=1) / denom
        rows.append(dict(policy=name, value_per_customer=s.mean(),
                         ci_low=np.quantile(b, .025), ci_high=np.quantile(b, .975),
                         diff_vs_reference=(s - ref).mean(),
                         diff_ci_low=np.quantile(d, .025), diff_ci_high=np.quantile(d, .975),
                         prob_beats_reference=float((d > 0).mean())))
    return pd.DataFrame(rows)


def dr_pseudo_outcomes(y, t, mu):
    """DR pseudo-outcome q[i, a] for every action; the value of any policy pi is mean(sum_a pi*q)."""
    n = len(y)
    p = np.bincount(t, minlength=4) / n
    q = np.asarray(mu, float).copy()
    q[np.arange(n), t] += (y - mu[np.arange(n), t]) / p[t]
    return q


def policy_value(pi, q):
    """Absolute DR estimate of NCM per customer under policy pi (not differenced)."""
    return (pi * q).sum(axis=1)


def hajek_value(pi, y, t):
    """Normalized IPW (Hajek) estimate of NCM per customer under pi; a model-free sensitivity check."""
    p = np.bincount(t, minlength=4) / len(y)
    w = pi[np.arange(len(y)), t] / p[t]
    return float((w * y).sum() / w.sum())


def expected_policy(effects, actions, decimals=9):
    """Tie-aware expectation of an allocation. Customers whose effect rows are identical are
    exchangeable, and the allocator fills tied slots at random, so the policy is really a lottery
    within each tie group: replace each one-hot row by its group's average assignment. Continuous
    models have singleton groups (unchanged); segment/constant models stop depending on one draw."""
    eff = np.where(np.isfinite(effects), effects, -1e18).round(decimals)
    _, grp = np.unique(eff, axis=0, return_inverse=True)
    oh = np.eye(4)[np.asarray(actions, int)]
    sums = np.zeros((grp.max() + 1, 4)); np.add.at(sums, grp, oh)
    return (sums / np.bincount(grp)[:, None])[grp]


def bootstrap_mean_ci(s, draws=BOOTSTRAP_DRAWS, seed=SEED):
    s = np.asarray(s, float)
    idx = np.random.default_rng(seed).integers(0, len(s), (draws, len(s)))
    b = s[idx].mean(axis=1)
    return float(np.quantile(b, .025)), float(np.quantile(b, .975))


def random_free_ship_draws(q, share, seeds, eligible=None):
    """Monte Carlo of the canonical simple benchmark: each seed picks floor(share * n) random
    eligible customers for FREE_SHIP, the rest NO_OFFER; returns the DR value vs NO_OFFER per seed."""
    n = len(q)
    elig = np.arange(n) if eligible is None else np.where(eligible)[0]
    k = int(np.floor(share * n))
    gain = q[:, 3] - q[:, 0]
    return np.array([gain[np.random.default_rng(s).choice(elig, k, replace=False)].sum() / n for s in seeds])


def prediction_diagnostics(mu, t, y, purchased):
    """Supporting (not selection) metrics: factual NCM accuracy and how well predicted factual NCM
    ranks purchasers. Recall is measured at k = number of actual purchasers."""
    from sklearn.metrics import average_precision_score
    pred = np.asarray(mu)[np.arange(len(y)), t]
    k = int(purchased.sum())
    top = np.argsort(-pred)[:k]
    return {"rmse": float(np.sqrt(np.mean((y - pred) ** 2))), "mae": float(np.mean(np.abs(y - pred))),
            "r2": float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            "pred_mean_ncm": float(pred.mean()), "obs_mean_ncm": float(y.mean()),
            "purchase_average_precision": float(average_precision_score(purchased, pred)),
            "purchase_recall_at_k": float(purchased[top].sum() / max(k, 1))}
