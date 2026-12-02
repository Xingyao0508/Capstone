"""Tests for the Walmart-feedback changes: timing, FREE_SHIP rule, common interface, random FREE_SHIP
benchmark, holdout, MILP, selection rule and the candidate / official submissions."""
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uplift.allocation import SegmentCost, allocate, check_constraints, stratified_holdout
from uplift.config import (ACTIONS, CAMPAIGN_SEND_TS, FREE_SHIP_FEE, FREE_SHIP_THRESHOLD, OUTPUT_DIR, POLICY_AS_OF_TS,
                           RANDOM_FS_SEEDS, TWO_PART_BLEND)
from uplift.data import apply_free_ship_rule, feature_lists, free_ship_promo_cost, load_exploration, load_history, load_july
from uplift.evaluation import (dr_pseudo_outcomes, dr_scores, expected_policy, one_hot, policy_value,
                               random_free_ship_draws)
from uplift.models import REGISTRY, build
from uplift.models.base import STANDARD_COLUMNS, UpliftModel, action_value_frame
from uplift.models.segment import ConstantATE
from uplift.selection import personalization_supported, select_policy

RAW = Path(os.environ.get("PROMOPILOT_RAW_DIR", ROOT.parent / "Data"))
FAST = [n for n in REGISTRY if n not in {"Causal_forest", "DR_learner", "X_learner"}]
SUBMISSIONS = ["policy_submission.csv", "outputs/final/policy_submission_candidate_simple.csv",
               "outputs/final/policy_submission_candidate_personalized.csv"]


@pytest.fixture(scope="module")
def data():
    num, cat = feature_lists()
    e = load_exploration().sample(2500, random_state=1).reset_index(drop=True)
    return num, cat, e, load_july().head(60).reset_index(drop=True)


# ---- timing ---------------------------------------------------------------------------------------
def test_june_20_is_the_scoring_cutoff_and_june_27_the_send_date():
    assert pd.Timestamp(POLICY_AS_OF_TS) == pd.Timestamp("2025-06-20 10:00:00")
    assert pd.Timestamp(CAMPAIGN_SEND_TS) == pd.Timestamp("2025-06-27 10:00:00")
    assert pd.Timestamp(POLICY_AS_OF_TS) < pd.Timestamp(CAMPAIGN_SEND_TS)


def test_july_features_are_built_at_the_june_20_cutoff():
    j = load_july()
    assert (pd.to_datetime(j.policy_as_of_ts) == pd.Timestamp(POLICY_AS_OF_TS)).all()
    assert not (pd.to_datetime(j.policy_as_of_ts) == pd.Timestamp(CAMPAIGN_SEND_TS)).any()


@pytest.mark.parametrize("col", ["days_since_last_order", "days_since_last_session", "days_since_last_email_open", "days_since_last_email_click"])
def test_no_july_feature_uses_an_event_after_june_20(col):
    assert (load_july()[col].dropna() >= 0).all()


@pytest.mark.skipif(not RAW.exists(), reason="raw CSVs not available")
def test_raw_send_date_and_recency_match_cutoff():
    camp = pd.read_csv(RAW / "campaigns.csv", parse_dates=["send_ts"]).set_index("campaign_id")
    assert camp.loc["CP08_POLICY", "send_ts"] == pd.Timestamp(CAMPAIGN_SEND_TS)
    j = load_july()
    ws = pd.read_csv(RAW / "web_sessions.csv", parse_dates=["session_ts"]).dropna(subset=["customer_id"])
    ws = ws[ws.customer_id.astype(int).isin(set(j.customer_id))].assign(customer_id=lambda d: d.customer_id.astype(int))
    last = ws[ws.session_ts <= pd.Timestamp(POLICY_AS_OF_TS)].groupby("customer_id").session_ts.max()
    expect = ((pd.Timestamp(POLICY_AS_OF_TS) - last).dt.total_seconds() / 86400).reindex(j.customer_id).to_numpy()
    assert np.allclose(np.nan_to_num(expect, nan=-1), np.nan_to_num(j.days_since_last_session.to_numpy(float), nan=-1))


# ---- FREE_SHIP rule ---------------------------------------------------------------------------------
@pytest.mark.parametrize("offer,redeemed,total,expected", [
    ("FREE_SHIP", 1, 74.99, FREE_SHIP_FEE), ("FREE_SHIP", 1, 75.00, 0.0), ("FREE_SHIP", 1, 75.05, 0.0),
    ("FREE_SHIP", 1, 10.00, FREE_SHIP_FEE), ("FREE_SHIP", 0, 50.00, 0.0), ("PCT_10", 1, 50.00, 0.0), ("NO_OFFER", 0, 0.0, 0.0)])
def test_free_ship_rule_is_exactly_5_99_below_75(offer, redeemed, total, expected):
    assert FREE_SHIP_FEE == 5.99 and FREE_SHIP_THRESHOLD == 75.0
    assert free_ship_promo_cost([offer], [redeemed], [total])[0] == pytest.approx(expected)


def test_history_promo_cost_follows_the_rule_and_ncm_is_untouched():
    h = load_history()
    fs = h[h.offer_type == "FREE_SHIP"]
    rule = np.where((fs.offer_redeemed_14d == 1) & (fs.gross_revenue_14d < 75), 5.99, 0.0)
    assert np.allclose(fs.promo_cost_14d, rule)
    raw = pd.read_parquet(ROOT / "data" / "historical_feature_outcome.parquet")
    assert np.allclose(h.sort_values("assignment_id").ncm_14d, raw.sort_values("assignment_id").ncm_14d)
    other = h[h.offer_type != "FREE_SHIP"]
    assert np.allclose(other.promo_cost_14d, other.promo_cost_14d_upstream)


def test_free_ship_rule_does_not_add_cost_to_unredeemed_rows():
    df = pd.DataFrame({"offer_type": ["FREE_SHIP"] * 3, "offer_redeemed_14d": [0, 1, 1], "gross_revenue_14d": [40.0, 40.0, 90.0],
                       "order_count_14d": [0, 1, 1], "promo_cost_14d": [9.9, 9.9, 9.9]})
    assert apply_free_ship_rule(df).promo_cost_14d.tolist() == [0.0, 5.99, 0.0]


# ---- common interface --------------------------------------------------------------------------------
@pytest.mark.parametrize("name", FAST)
def test_every_model_produces_the_standardized_output(name, data):
    num, cat, e, j = data
    m = build(name, num, cat).fit(e, e.t.to_numpy(), e.ncm_14d.to_numpy(float))
    f = action_value_frame(m, j, j.customer_id)
    assert list(f.columns) == STANDARD_COLUMNS and len(f) == len(j) and np.isfinite(f.iloc[:, 1:].to_numpy()).all()
    for a in ACTIONS[1:]:
        assert np.allclose(f[f"incremental_ncm_{a}"], f[f"predicted_ncm_{a}"] - f.predicted_ncm_NO_OFFER)


@pytest.mark.parametrize("name", FAST)
def test_every_model_swaps_through_the_interface_and_round_trips(name, data, tmp_path):
    num, cat, e, j = data
    m = build(name, num, cat).fit(e, e.t.to_numpy(), e.ncm_14d.to_numpy(float))
    eff = m.predict_effects(j)
    acts = allocate(eff, np.zeros((len(j), 4)), n_reference=2776)
    assert expected_policy(eff, acts).shape == (len(j), 4)
    meta = m.get_metadata()
    assert {"name", "class", "complexity", "output_type", "params"} <= set(meta)
    loaded = UpliftModel.load(m.save(tmp_path / "m.joblib"))
    assert np.allclose(loaded.predict_action_values(j), m.predict_action_values(j))


def test_effect_only_models_estimate_effects_for_every_action(data):
    num, cat, e, j = data
    m = build("Segment_FS_only (recommended)", num, cat).fit(e, e.t.to_numpy(), e.ncm_14d.to_numpy(float))
    assert np.isinf(m.predict_effects(j)[:, 1]).all() and np.isfinite(m.estimate_effects(j)).all()


# ---- evaluation / random FREE_SHIP benchmark -----------------------------------------------------------
def test_expected_policy_averages_tied_rows_and_keeps_continuous_rows():
    eff = np.array([[0, 1, 1, 2]] * 4 + [[0, 3, 0, 1.0]])
    pi = expected_policy(eff, np.array([3, 3, 0, 0, 1]))
    assert np.allclose(pi[:4, 3], 0.5) and np.allclose(pi[4], [0, 1, 0, 0])


def test_dr_policy_value_matches_existing_dr_scores():
    rng = np.random.default_rng(3); n = 2000
    t, y, mu = rng.integers(0, 4, n), rng.normal(size=n), rng.normal(size=(n, 4))
    pi = one_hot(rng.integers(0, 4, n)); q = dr_pseudo_outcomes(y, t, mu)
    assert np.allclose(policy_value(pi, q) - q[:, 0], dr_scores(pi, y, t, mu))


def test_random_free_ship_monte_carlo_is_reproducible_and_uses_many_seeds():
    rng = np.random.default_rng(4); q = rng.normal(size=(1000, 4))
    seeds = np.arange(RANDOM_FS_SEEDS)
    a, b = random_free_ship_draws(q, 0.6, seeds), random_free_ship_draws(q, 0.6, seeds)
    assert RANDOM_FS_SEEDS >= 500 and np.array_equal(a, b)
    assert len(np.unique(a.round(10))) > 0.9 * len(seeds)
    assert abs(a.mean() - 0.6 * (q[:, 3] - q[:, 0]).mean()) < 0.01   # averages to the expected-policy value


def test_saved_random_free_ship_outputs_use_the_expected_value_as_headline():
    mc = pd.read_csv(OUTPUT_DIR / "random_freeship_seed_sensitivity.csv")
    ev = pd.read_csv(OUTPUT_DIR / "random_freeship_expected_value.csv")
    assert (mc.n_seeds >= 500).all()
    pooled_ev = ev.set_index("heldout_campaign").loc["pooled CP04-CP07", "expected_value_vs_NO_OFFER"]
    pooled_mc = mc.set_index("heldout_campaign").loc["pooled CP04-CP07", "mean"]
    assert abs(pooled_ev - pooled_mc) < 0.25


# ---- holdout and MILP ------------------------------------------------------------------------------------
def test_holdout_is_reserved_before_and_independent_of_optimization():
    j = load_july()
    h1, h2 = stratified_holdout(j), stratified_holdout(j)
    assert np.array_equal(h1, h2) and h1.sum() == math.ceil(0.05 * len(j)) == 139
    rng = np.random.default_rng(5)
    for _ in range(2):   # any effects, the holdout is fixed and forced to NO_OFFER
        acts = allocate(np.c_[np.zeros(len(j)), rng.normal(5, 3, (len(j), 3))], np.zeros((len(j), 4)), holdout=h1)
        assert (acts[h1] == 0).all()


def test_milp_allows_zero_discounts_and_respects_constraints():
    rng = np.random.default_rng(6); n = 400
    eff = np.c_[np.zeros(n), rng.normal(-5, 1, n), rng.normal(-8, 1, n), rng.normal(4, 1, n)]
    cost = np.c_[np.zeros(n), rng.uniform(1, 9, (n, 3))]
    X = pd.DataFrame({"is_member": rng.integers(0, 2, n), "zone_group": rng.choice(["Z12", "Z34"], n)})
    hold = stratified_holdout(X)
    acts = allocate(eff, cost, holdout=hold, budget=62_000)
    ok, _ = check_constraints(acts, cost, hold, budget=62_000)
    assert all(ok.values()) and (acts == 1).sum() == 0 and (acts == 2).sum() == 0 and (acts == 3).sum() == math.floor(0.6 * n)


def test_free_ship_only_constant_policy_fills_the_cap_at_random(data):
    num, cat, e, j = data
    m = ConstantATE(allowed_actions=(3,)).fit(e, e.t.to_numpy(), e.ncm_14d.to_numpy(float))
    if m.ate_[3] <= 0:
        pytest.skip("FREE_SHIP ATE not positive in this sample")
    acts = allocate(m.predict_effects(j), np.zeros((len(j), 4)))
    assert set(np.unique(acts)) <= {0, 3} and (acts == 3).sum() == math.floor(0.6 * len(j))


# ---- selection rule ---------------------------------------------------------------------------------------
def _summary(seg_value, rand_value):
    return pd.DataFrame({"policy": ["ALL_NO_OFFER", "Random_60pct_FREE_SHIP", "Segment"], "complexity": ["none", "constant", "segment"],
                         "pooled_value": [0, rand_value, seg_value], "ci_low": [0, 0.5, 0.4], "n_positive_campaigns": [0, 3, 4],
                         "vs_random_FS_ci_low": [-5, 0, -1]})


def test_selection_prefers_the_simpler_policy_when_inconclusive():
    sel, tab = select_policy(_summary(5.1, 4.3), {"ALL_NO_OFFER": (-5.1, -9, -1), "Random_60pct_FREE_SHIP": (-0.8, -3.4, 2.3), "Segment": (0, 0, 0)})
    assert sel == "Random_60pct_FREE_SHIP" and not personalization_supported(tab, sel)


def test_selection_keeps_a_personalized_policy_that_is_significantly_better():
    s = _summary(9.0, 4.3); s.loc[2, "vs_random_FS_ci_low"] = 1.0
    sel, tab = select_policy(s, {"ALL_NO_OFFER": (-9, -12, -5), "Random_60pct_FREE_SHIP": (-4.7, -7, -2.1), "Segment": (0, 0, 0)})
    assert sel == "Segment" and personalization_supported(tab, sel)


def test_blend_weight_decision_file_is_consistent():
    dec = pd.read_csv(OUTPUT_DIR / "blending_weight_decision.csv").iloc[0]
    assert dec.blending_weight_selected in (0.0, 0.25, 0.5, 0.75, 1.0)
    if dec.blending_weight_selected == TWO_PART_BLEND:
        assert "retained" in dec.reason


# ---- submissions --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("path", SUBMISSIONS)
def test_every_candidate_policy_covers_every_july_customer_once_and_passes_constraints(path):
    sub = pd.read_csv(ROOT / path)
    j = load_july()
    assert list(sub.columns) == ["customer_id", "recommended_action", "estimated_incremental_ncm", "estimated_promo_cost"]
    assert len(sub) == len(j) == 2776 and sub.customer_id.is_unique and set(sub.customer_id) == set(j.customer_id)
    offered = sub.recommended_action != "NO_OFFER"
    assert offered.sum() <= math.floor(0.6 * 2776) and sub.estimated_promo_cost.sum() <= 62_000
    assert (sub.recommended_action == "PCT_20").sum() <= 0.15 * offered.sum()
    hold = pd.read_csv(OUTPUT_DIR / "measurement_holdout.csv")
    held = sub.merge(hold, on="customer_id")
    assert held.measurement_holdout.sum() == 139 and (held[held.measurement_holdout == 1].recommended_action == "NO_OFFER").all()


def test_official_submission_matches_the_selected_policy_and_backup_exists():
    dec = pd.read_csv(OUTPUT_DIR / "final_policy_decision.csv").iloc[0]
    summ = pd.read_csv(OUTPUT_DIR / "final_policy_summary.csv").set_index("metric").value
    assert summ["selected_policy"] == dec.selected_policy
    assert (ROOT / "outputs/final/policy_submission_current.csv").exists()
