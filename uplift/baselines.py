"""The policies every model must beat. Each returns an (n, 4) probability matrix."""
import math

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import MAX_OFFER_SHARE, SEED
from .models.meta import preprocessor


def all_no_offer(n):
    pi = np.zeros((n, 4)); pi[:, 0] = 1
    return pi


def random_free_ship(n, share=MAX_OFFER_SHARE):
    """Expected value of sending FREE_SHIP to a random `share` of customers."""
    pi = np.zeros((n, 4)); pi[:, 0] = 1 - share; pi[:, 3] = share
    return pi


def historical_mix(n, mix, share=MAX_OFFER_SHARE):
    """Required baseline 3: the company's business_rule offer mix, given to a random
    `share` of customers (historical offer rate exceeds the 60% cap)."""
    pi = np.zeros((n, 4)); pi[:, 0] = 1 - share
    for a, w in mix.items():
        pi[:, a] = share * w
    return pi


def fit_propensity(train_all, num, cat):
    """Required baseline 2 scorer: the team's logistic purchase-propensity model
    (C=0.01, all historical assignments, offer excluded)."""
    pipe = Pipeline([("pre", preprocessor(num, cat)), ("sc", StandardScaler()),
                     ("lr", LogisticRegression(C=0.01, max_iter=2000, random_state=SEED))])
    return pipe.fit(train_all[num + cat], train_all.purchase_14d)


def propensity_pct10(propensity, costs_pct10, budget, holdout=None, share=MAX_OFFER_SHARE):
    """PCT_10 to the highest-propensity customers until the budget or the offer cap binds."""
    n = len(propensity)
    order = np.argsort(-propensity)
    if holdout is not None:
        order = order[~holdout[order]]
    act = np.zeros(n, int)
    spend, cap = 0.0, math.floor(share * n)
    for i in order:
        if (act > 0).sum() >= cap or spend + costs_pct10[i] > budget:
            break
        act[i] = 1; spend += costs_pct10[i]
    return act
