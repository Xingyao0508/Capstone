"""Conventional causal ML models behind the common interface.

All use the 43 pre-decision features with the team's preprocessing (median
imputation + missing flags, one-hot categoricals with a 'Missing' level).
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from .base import UpliftModel

LGB_PARAMS = dict(n_estimators=150, learning_rate=0.03, num_leaves=4, min_child_samples=50,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5,
                  random_state=42, verbose=-1)


def _canon(v):
    return v.astype(object).where(pd.notna(v), "Missing")


def preprocessor(num, cat):
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), num),
        ("cat", Pipeline([("canon", FunctionTransformer(_canon, feature_names_out="one-to-one")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
    ])


class _Featurized(UpliftModel):
    def __init__(self, num, cat):
        self.num, self.cat = list(num), list(cat)

    def _fit_pre(self, X):
        self.pre_ = preprocessor(self.num, self.cat).fit(X[self.num + self.cat])
        return self._tx(X)

    def _tx(self, X):
        return np.asarray(self.pre_.transform(X[self.num + self.cat]), float)

    def _fit_baseline(self, Z, t, y):
        """Adapter for effect-only learners: NO_OFFER outcome model on control rows."""
        self.mu0_ = lgb.LGBMRegressor(**LGB_PARAMS).fit(Z[t == 0], y[t == 0])

    def predict_action_values(self, X):
        mu0 = self.mu0_.predict(self._tx(X))
        return self._check_values(mu0[:, None] + self.predict_effects(X), len(X))


class SLearner(_Featurized):
    name = "S_learner"

    def fit(self, X, t, y):
        Z = self._fit_pre(X)
        self.m_ = lgb.LGBMRegressor(**LGB_PARAMS).fit(np.column_stack([Z, np.eye(4)[t][:, 1:]]), y)
        return self

    def predict_action_values(self, X):
        Z = self._tx(X)
        return self._check_values(np.column_stack([self.m_.predict(np.column_stack([Z, np.tile(np.eye(4)[a][1:], (len(Z), 1))]))
                                                   for a in range(4)]), len(X))

    def predict_effects(self, X):
        mu = self.predict_action_values(X)
        return self._check(mu - mu[:, [0]], len(X))


class TLearner(_Featurized):
    name = "T_learner"

    def fit(self, X, t, y):
        Z = self._fit_pre(X)
        self.m_ = [lgb.LGBMRegressor(**LGB_PARAMS).fit(Z[t == a], y[t == a]) for a in range(4)]
        return self

    def predict_action_values(self, X):
        Z = self._tx(X)
        return self._check_values(np.column_stack([m.predict(Z) for m in self.m_]), len(X))

    def predict_effects(self, X):
        mu = self.predict_action_values(X)
        return self._check(mu - mu[:, [0]], len(X))


class XLearner(_Featurized):
    """X-learner for a randomized multi-arm design (propensities are constant)."""
    name = "X_learner"
    output_type = "effects + baseline adapter (own NO_OFFER outcome model)"

    def fit(self, X, t, y):
        Z = self._fit_pre(X)
        mu = [lgb.LGBMRegressor(**LGB_PARAMS).fit(Z[t == a], y[t == a]) for a in range(4)]
        self.tau_ = {}
        for a in (1, 2, 3):
            d1 = y[t == a] - mu[0].predict(Z[t == a])
            d0 = mu[a].predict(Z[t == 0]) - y[t == 0]
            g1 = lgb.LGBMRegressor(**LGB_PARAMS).fit(Z[t == a], d1)
            g0 = lgb.LGBMRegressor(**LGB_PARAMS).fit(Z[t == 0], d0)
            w = (t == a).sum() / ((t == a).sum() + (t == 0).sum())
            self.tau_[a] = (g0, g1, w)
        self.mu0_ = mu[0]
        return self

    def predict_effects(self, X):
        Z = self._tx(X)
        out = np.zeros((len(Z), 4))
        for a, (g0, g1, w) in self.tau_.items():
            out[:, a] = w * g0.predict(Z) + (1 - w) * g1.predict(Z)
        return self._check(out, len(X))


class DRLearnerModel(_Featurized):
    name = "DR_learner"
    output_type = "effects + baseline adapter (NO_OFFER LightGBM)"

    def fit(self, X, t, y):
        from econml.dr import DRLearner
        Z = self._fit_pre(X)
        self.m_ = DRLearner(model_propensity=DummyClassifier(strategy="prior"),
                            model_regression=lgb.LGBMRegressor(**LGB_PARAMS),
                            model_final=lgb.LGBMRegressor(**{**LGB_PARAMS, "n_estimators": 100,
                                                              "min_child_samples": 150}),
                            cv=3, random_state=42, min_propensity=0.05)
        self.m_.fit(y, t, X=Z)
        self._fit_baseline(Z, t, y)
        return self

    def predict_effects(self, X):
        Z = self._tx(X)
        out = np.column_stack([np.zeros(len(Z))] + [self.m_.effect(Z, T0=0, T1=a).ravel() for a in (1, 2, 3)])
        return self._check(out, len(X))


class CausalForestModel(_Featurized):
    name = "Causal_forest"
    output_type = "effects + baseline adapter (NO_OFFER LightGBM)"

    def fit(self, X, t, y):
        from econml.dml import CausalForestDML
        Z = self._fit_pre(X)
        self.m_ = CausalForestDML(model_y=lgb.LGBMRegressor(**LGB_PARAMS),
                                  model_t=DummyClassifier(strategy="prior"), discrete_treatment=True,
                                  n_estimators=400, min_samples_leaf=40, max_depth=6, cv=3, random_state=42)
        self.m_.fit(y, t, X=Z)
        self._fit_baseline(Z, t, y)
        return self

    def predict_effects(self, X):
        Z = self._tx(X)
        out = np.column_stack([np.zeros(len(Z))] + [self.m_.effect(Z, T0=0, T1=a).ravel() for a in (1, 2, 3)])
        return self._check(out, len(X))
