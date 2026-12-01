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
    return (pi * q).sum(1) - q[:, 0]


def cluster_bootstrap(scores_by_policy, customers, reference, draws=BOOTSTRAP_DRAWS, seed=SEED):
    """Customer-cluster bootstrap of pooled means and paired differences vs `reference`."""
    codes, uniq = pd.factorize(pd.Series(customers))
    k = len(uniq)
    W = np.random.default_rng(seed).multinomial(k, np.full(k, 1 / k), size=draws)[:, codes]
    denom = W.sum(1)
    ref = scores_by_policy[reference]
    rows = []
    for name, s in scores_by_policy.items():
        b = (W * s).sum(1) / denom
        d = (W * (s - ref)).sum(1) / denom
        rows.append(dict(policy=name, value_per_customer=s.mean(),
                         ci_low=np.quantile(b, .025), ci_high=np.quantile(b, .975),
                         diff_vs_reference=(s - ref).mean(),
                         diff_ci_low=np.quantile(d, .025), diff_ci_high=np.quantile(d, .975),
                         prob_beats_reference=float((d > 0).mean())))
    return pd.DataFrame(rows)
