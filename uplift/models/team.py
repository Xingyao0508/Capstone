"""Faithful re-implementations of the team's two earlier causal models, so they
can be scored inside the same rolling backtest.

TeamTLearnerXGB  - team pipeline notebook 06 (Capstone commit ea950d0): one XGBRegressor per action,
                   100 trees, depth 1, lr 0.03, min_child_weight 10, subsample/colsample
                   0.8, reg_lambda 5.
TeamTwoPartXGB   - ciciiiyaoyf/PromoPilot models.py (HURDLE_XGB_HALF): shared
                   purchase classifier (150 trees, depth 2, mcw 20, lambda 20) x
                   purchaser-margin regressor (100 trees, depth 2, mcw 10, lambda 30),
                   action as a categorical input, margin blended 0.5 with the
                   action's purchaser mean.

Blend (TWO_PART_BLEND, default 0.5): predicted purchaser margin for action a =
    blend * regressor(X, a) + (1 - blend) * mean purchaser NCM of action a in training.
It shrinks the noisy margin regressor toward the action's average margin, so it changes
predicted NCM, therefore the treatment effects and the allocated policy (validated in
scripts/07_blend_validation.py).
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from xgboost import XGBClassifier, XGBRegressor

from ..config import ACTIONS, TWO_PART_BLEND
from .base import UpliftModel
from .meta import _canon, preprocessor


class TeamTLearnerXGB(UpliftModel):
    name = "Team_T_learner_XGB"

    def __init__(self, num, cat):
        self.num, self.cat = list(num), list(cat)

    def fit(self, X, t, y):
        cols = self.num + self.cat
        self.m_ = []
        for a in range(4):
            pipe = Pipeline([("pre", preprocessor(self.num, self.cat)),
                             ("xgb", XGBRegressor(n_estimators=100, max_depth=1, learning_rate=0.03,
                                                  min_child_weight=10, subsample=0.8, colsample_bytree=0.8,
                                                  reg_lambda=5, tree_method="hist", random_state=42, n_jobs=2))])
            self.m_.append(pipe.fit(X.loc[t == a, cols], y[t == a]))
        return self

    def predict_action_values(self, X):
        return self._check_values(np.column_stack([m.predict(X[self.num + self.cat]) for m in self.m_]), len(X))

    def predict_effects(self, X):
        mu = self.predict_action_values(X)
        return self._check(mu - mu[:, [0]], len(X))


class TeamTwoPartXGB(UpliftModel):
    name = "Team_two_part_XGB"

    def __init__(self, num, cat, blend=TWO_PART_BLEND):
        self.num, self.cat, self.blend = list(num), list(cat), blend

    def _pipe(self, purchase):
        pre = ColumnTransformer([
            ("num", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), self.num),
            ("cat", Pipeline([("canon", FunctionTransformer(_canon, feature_names_out="one-to-one")),
                              ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
             self.cat + ["_action"]),
        ])
        p = dict(n_estimators=150 if purchase else 100, max_depth=2, learning_rate=0.03,
                 min_child_weight=20 if purchase else 10, reg_lambda=20.0 if purchase else 30.0,
                 subsample=0.8, colsample_bytree=0.8, tree_method="hist", random_state=42, n_jobs=2)
        learner = (XGBClassifier(objective="binary:logistic", eval_metric="logloss", **p) if purchase
                   else XGBRegressor(objective="reg:squarederror", **p))
        return Pipeline([("pre", pre), ("model", learner)])

    def fit(self, X, t, y):
        # purchase flag is read only at fit time; predictions never touch outcome columns
        bought = (X["purchase_14d"].to_numpy() == 1) if "purchase_14d" in X else (y != 0)
        F = X[self.num + self.cat].assign(_action=np.array(ACTIONS)[t])
        self.mean_margin_ = np.array([y[bought & (t == a)].mean() for a in range(4)])
        self.p_ = self._pipe(True).fit(F, bought.astype(int))
        self.m_ = self._pipe(False).fit(F[bought], y[bought])
        return self

    def predict_purchase(self, X):
        """Purchase probability per action (the model's first part), (n, 4)."""
        return np.column_stack([self.p_.predict_proba(X[self.num + self.cat].assign(_action=act))[:, 1] for act in ACTIONS])

    def predict_action_values(self, X):
        mu = []
        for a, act in enumerate(ACTIONS):
            F = X[self.num + self.cat].assign(_action=act)
            margin = self.blend * self.m_.predict(F) + (1 - self.blend) * self.mean_margin_[a]
            mu.append(self.p_.predict_proba(F)[:, 1] * margin)
        return self._check_values(np.column_stack(mu), len(X))

    def predict_effects(self, X):
        mu = self.predict_action_values(X)
        return self._check(mu - mu[:, [0]], len(X))
