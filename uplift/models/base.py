"""The one interface every causal model implements.

    model.fit(X, t, y)          X: customer DataFrame (features + segment columns)
                                t: int array, action index 0..3 (ACTIONS order)
                                y: float array, 14-day NCM
    model.predict_effects(X)    -> (n, 4) array of incremental NCM versus NO_OFFER;
                                column 0 is always 0.

Fitting uses randomized exploration rows only. Evaluation, July scoring and the
MILP allocator call nothing else, so models are swapped by changing one name.
"""
from abc import ABC, abstractmethod

import numpy as np


class UpliftModel(ABC):
    name = "base"

    @abstractmethod
    def fit(self, X, t, y):
        ...

    @abstractmethod
    def predict_effects(self, X):
        ...

    @staticmethod
    def _check(effects, n):
        effects = np.asarray(effects, float)
        if effects.shape != (n, 4) or not np.isfinite(effects).all():
            raise ValueError("predict_effects must return a finite (n, 4) array")
        if not np.allclose(effects[:, 0], 0):
            raise ValueError("NO_OFFER effect must be 0")
        return effects
