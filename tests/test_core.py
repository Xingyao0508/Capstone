import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uplift.allocation import allocate, check_constraints, stratified_holdout
from uplift.data import feature_lists, load_exploration, load_july, OUTCOME_COLUMNS
from uplift.evaluation import dr_scores, one_hot
from uplift.models import REGISTRY, build
from uplift.models.segment import SegmentUplift


def test_no_outcome_or_treatment_columns_are_predictors():
    num, cat = feature_lists()
    assert not (set(num + cat) & (OUTCOME_COLUMNS | {"offer_type", "assignment_source", "t"}))


def test_july_has_every_predictor_and_no_outcomes():
    num, cat = feature_lists()
    j = load_july()
    assert set(num + cat) <= set(j.columns)
    assert not (set(j.columns) & OUTCOME_COLUMNS)
    assert j.customer_id.is_unique and len(j) == 2776


@pytest.mark.parametrize("name", [n for n in REGISTRY if n not in {"Causal_forest", "DR_learner", "X_learner"}])
def test_every_model_honours_the_interface(name):
    num, cat = feature_lists()
    e = load_exploration().sample(3000, random_state=0).reset_index(drop=True)
    m = build(name, num, cat).fit(e, e.t.to_numpy(), e.ncm_14d.to_numpy(float))
    eff = m.predict_effects(load_july().head(50))
    assert eff.shape == (50, 4) and np.allclose(eff[:, 0], 0)


def test_segment_model_recovers_planted_effects():
    rng = np.random.default_rng(0)
    n = 40_000
    X = pd.DataFrame({"is_member": rng.integers(0, 2, n), "zone_group": rng.choice(["Z12", "Z34"], n)})
    t = rng.integers(0, 4, n)
    truth = np.where((X.is_member == 0) & (X.zone_group == "Z12"), 10.0, -5.0)
    y = rng.normal(0, 5, n) + (t == 3) * truth
    eff = SegmentUplift(k=0).fit(X, t, y).predict_effects(X)
    assert abs(eff[truth == 10, 3].mean() - 10) < 0.5 and abs(eff[truth == -5, 3].mean() + 5) < 0.5


def test_allocator_respects_every_constraint():
    rng = np.random.default_rng(1)
    n = 500
    eff = np.c_[np.zeros(n), rng.normal(5, 3, (n, 3))]
    eff[:, 2] += 10          # PCT_20 looks best for everyone -> its cap must bind
    cost = np.c_[np.zeros(n), rng.uniform(1, 30, (n, 3))]
    X = pd.DataFrame({"is_member": rng.integers(0, 2, n), "zone_group": rng.choice(["Z12", "Z34"], n)})
    hold = stratified_holdout(X)
    acts = allocate(eff, cost, holdout=hold, budget=3_000)
    ok, spend = check_constraints(acts, cost, hold, budget=3_000)
    assert all(ok.values()), ok
    assert hold.sum() == math.ceil(0.05 * n)
    assert (acts == 2).sum() <= 0.15 * (acts > 0).sum() + 1e-9


def test_dr_score_is_unbiased_for_constant_effect():
    rng = np.random.default_rng(2)
    n = 200_000
    t = rng.integers(0, 4, n)
    y = rng.normal(0, 10, n) + 3.0 * (t == 3)
    mu = np.zeros((n, 4))               # deliberately wrong nuisance model
    assert abs(dr_scores(one_hot(np.full(n, 3)), y, t, mu).mean() - 3.0) < 0.15


def test_submission_file_is_valid():
    root = Path(__file__).resolve().parents[1]
    sub = pd.read_csv(root / "policy_submission.csv")
    assert list(sub.columns) == ["customer_id", "recommended_action", "estimated_incremental_ncm", "estimated_promo_cost"]
    assert len(sub) == 2776 and sub.customer_id.is_unique
    assert set(sub.recommended_action) <= {"NO_OFFER", "PCT_10", "PCT_20", "FREE_SHIP"}
    offered = sub.recommended_action != "NO_OFFER"
    assert offered.sum() <= math.floor(0.6 * 2776)
    assert sub.estimated_promo_cost.sum() <= 62_000
    assert (sub.recommended_action == "PCT_20").sum() <= 0.15 * offered.sum()
    assert (~offered).sum() >= math.ceil(0.05 * 2776)
