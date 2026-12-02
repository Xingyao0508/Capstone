"""The one interface every causal model implements.

    model.fit(X, t, y)              X: customer DataFrame (features + segment columns)
                                    t: int array, action index 0..3 (ACTIONS order)
                                    y: float array, 14-day NCM
    model.predict_effects(X)        -> (n, 4) incremental NCM vs NO_OFFER used for ALLOCATION;
                                    column 0 is always 0; -inf marks an action the policy may not use
    model.predict_action_values(X)  -> (n, 4) predicted NCM under each action (potential outcomes)
    model.save(path) / UpliftModel.load(path) / model.get_metadata()

Models that estimate effects directly (segment, constant, DR, causal forest) produce potential
outcomes through a documented adapter: predicted_ncm[a] = baseline_NO_OFFER(X) + effect[a].
Fitting uses randomized exploration rows only. Evaluation, July scoring and the MILP call only
this interface, so models are swapped by changing one name.
"""
from abc import ABC, abstractmethod

import joblib
import numpy as np
import pandas as pd

from ..config import ACTIONS

STANDARD_COLUMNS = ["customer_id"] + [f"predicted_ncm_{a}" for a in ACTIONS] + [f"incremental_ncm_{a}" for a in ACTIONS[1:]]


class UpliftModel(ABC):
    name = "base"
    complexity = "ml"                  # "constant" < "segment" < "ml"; used by the selection rule
    output_type = "potential_outcomes"  # or "effects + baseline adapter"

    @abstractmethod
    def fit(self, X, t, y):
        ...

    @abstractmethod
    def predict_effects(self, X):
        ...

    def estimate_effects(self, X):
        """Unrestricted effect estimates for every action (allocation restrictions removed)."""
        return self.predict_effects(X)

    @abstractmethod
    def predict_action_values(self, X):
        ...

    def save(self, path):
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path):
        model = joblib.load(path)
        if not isinstance(model, UpliftModel):
            raise TypeError(f"{path} does not hold an UpliftModel")
        return model

    def get_metadata(self):
        params = {k: v for k, v in vars(self).items() if not k.endswith("_") and isinstance(v, (int, float, str, bool, list, tuple, set))}
        return {"name": self.name, "class": type(self).__name__, "complexity": self.complexity,
                "output_type": self.output_type, "params": {k: (sorted(v) if isinstance(v, set) else v) for k, v in params.items()}}

    @staticmethod
    def _check(effects, n):
        effects = np.asarray(effects, float)
        if effects.shape != (n, 4) or not np.isfinite(effects).all():
            raise ValueError("predict_effects must return a finite (n, 4) array")
        if not np.allclose(effects[:, 0], 0):
            raise ValueError("NO_OFFER effect must be 0")
        return effects

    @staticmethod
    def _check_values(mu, n):
        mu = np.asarray(mu, float)
        if mu.shape != (n, 4) or not np.isfinite(mu).all():
            raise ValueError("predict_action_values must return a finite (n, 4) array")
        return mu


def action_value_frame(model, X, customer_ids):
    """Standardized customer-level output shared by every model (the evaluator and optimizer
    never need to know which model produced it): incremental = predicted(action) - predicted(NO_OFFER)."""
    mu = model.predict_action_values(X)
    out = pd.DataFrame({"customer_id": np.asarray(customer_ids)})
    for i, a in enumerate(ACTIONS):
        out[f"predicted_ncm_{a}"] = mu[:, i]
    for i, a in enumerate(ACTIONS[1:], start=1):
        out[f"incremental_ncm_{a}"] = mu[:, i] - mu[:, 0]
    return out[STANDARD_COLUMNS]
