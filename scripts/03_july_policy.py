"""Deploy the policy chosen by 09_policy_selection.py to July (CP08) and write the submission.

Timing (Walmart): features are built at the June 20 scoring cutoff (verified by 00_verify_july_timing.py);
the campaign is sent June 27, so a July 14-day outcome window would start June 27.
Steps: back up the current official submission -> reserve the 5% stratified random holdout BEFORE
optimization -> fit the selected policy's model on all randomized history -> expected promo cost
(segment means of the rule-based promo_cost_14d) -> MILP -> candidate files -> official submission.
Because July outcomes do not exist, each July policy is also valued under four "referees"
(R1/R2 raw randomized cell effects, R3/R4 the earlier team models' own July predictions).
Outputs: policy_submission.csv (root + outputs/), outputs/final/policy_submission_{current,
candidate_simple,candidate_personalized}.csv, outputs/july_*.csv, measurement_holdout_balance.csv,
final_policy_summary.csv, figures/final_july_action_mix.png
"""
import math
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uplift import baselines as B
from uplift.allocation import SegmentCost, allocate, check_constraints, stratified_holdout
from uplift.config import (ACTIONS, A_INDEX, BUDGET, CAMPAIGN_SEND_TS, DATA_DIR, HOLDOUT_SHARE, MAX_OFFER_SHARE,
                           MAX_PCT20_SHARE_OF_OFFERS, OUTPUT_DIR, POLICY_AS_OF_TS, ROOT)
from uplift.data import feature_lists, load_history, load_july
from uplift.models import build
from uplift.models.base import action_value_frame
from uplift.models.segment import ConstantATE

FINAL, FIG = OUTPUT_DIR / "final", OUTPUT_DIR / "figures"
SUB_COLS = ["customer_id", "recommended_action", "estimated_incremental_ncm", "estimated_promo_cost"]
BALANCE = ["customer_tenure_days", "is_member", "prior_order_count", "days_since_last_order", "days_since_last_session",
           "sessions_30d", "propensity"]


def deploy_model(policy, num, cat):
    """Map a selected policy name to the model whose effects the MILP allocates."""
    if policy == "Random_60pct_FREE_SHIP":   # FREE_SHIP has one pooled effect, so the MILP fills the cap at random
        return ConstantATE(allowed_actions=(3,), name="Random_60pct_FREE_SHIP")
    return build(policy, num, cat)


def run_policy(policy, e, j, holdout, costs, num, cat):
    model = deploy_model(policy, num, cat).fit(e, e.t.to_numpy(), e.ncm_14d.to_numpy(float))
    effects = model.predict_effects(j)
    acts = allocate(effects, costs, holdout=holdout)          # raises unless the MILP is solved to optimality
    checks, spend = check_constraints(acts, costs, holdout)
    assert all(checks.values()), (policy, checks)
    est = model.estimate_effects(j)
    n = len(j)
    sub = pd.DataFrame({"customer_id": j.customer_id.to_numpy(), "recommended_action": np.array(ACTIONS)[acts],
                        "estimated_incremental_ncm": est[np.arange(n), acts].round(4),
                        "estimated_promo_cost": costs[np.arange(n), acts].round(4)})
    assert list(sub.columns) == SUB_COLS and sub.customer_id.is_unique and len(sub) == n
    return model, acts, sub, checks, spend


def raw_cell_effects(e, X, cols):
    key_e = e[cols].astype(str).agg("|".join, axis=1)
    key_x = X[cols].astype(str).agg("|".join, axis=1).to_numpy()
    ate = np.array([e.ncm_14d[e.t == a].mean() - e.ncm_14d[e.t == 0].mean() for a in range(4)])
    out = np.zeros((len(X), 4))
    for k in np.unique(key_x):
        g = e[key_e == k]
        for a in (1, 2, 3):
            ok = (g.t == a).sum() >= 20 and (g.t == 0).sum() >= 20
            out[key_x == k, a] = (g.ncm_14d[g.t == a].mean() - g.ncm_14d[g.t == 0].mean()) if ok else ate[a]
    return out


def prev_values(path, ids):
    v = pd.read_csv(path).pivot(index="customer_id", columns="action", values="estimated_incremental_ncm")
    return v.reindex(ids)[ACTIONS].to_numpy(float)


def prev_actions(path, ids):
    return pd.read_csv(path).set_index("customer_id").recommended_action.reindex(ids).map(A_INDEX).to_numpy(int)


def main():
    FINAL.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    if not (FINAL / "policy_submission_current.csv").exists():     # one-time backup of the pre-feedback submission
        shutil.copy(ROOT / "policy_submission.csv", FINAL / "policy_submission_current.csv")
    current = pd.read_csv(FINAL / "policy_submission_current.csv")
    decision = pd.read_csv(OUTPUT_DIR / "final_policy_decision.csv").iloc[0]
    selected, personalized = decision.selected_policy, decision.best_personalized_policy
    num, cat = feature_lists()
    hist = load_history()
    e = hist[hist.assignment_source == "exploration"].reset_index(drop=True)
    j = load_july().sort_values("customer_id").reset_index(drop=True)
    assert (pd.to_datetime(j.policy_as_of_ts) == pd.Timestamp(POLICY_AS_OF_TS)).all(), "July features must use the June 20 cutoff"
    ids, n = j.customer_id.to_numpy(), len(j)

    # holdout first: random, stratified on pre-decision segments, independent of any model score
    holdout = stratified_holdout(j)
    prop = B.fit_propensity(hist, num, cat).predict_proba(j[num + cat])[:, 1]
    jb = j.assign(propensity=prop)
    bal = pd.DataFrame({"holdout_mean": jb.loc[holdout, BALANCE].mean(), "non_holdout_mean": jb.loc[~holdout, BALANCE].mean(),
                        "pooled_sd": jb[BALANCE].std()})
    bal["standardized_difference"] = (bal.holdout_mean - bal.non_holdout_mean) / bal.pooled_sd
    for c in ["customer_tier", "shipping_zone", "region"]:
        for lvl in sorted(jb[c].dropna().unique()):
            m = (jb[c] == lvl).astype(float)
            sd = m.std()
            bal.loc[f"{c}={lvl}"] = [m[holdout].mean(), m[~holdout].mean(), sd, (m[holdout].mean() - m[~holdout].mean()) / sd if sd else 0.0]
    bal.rename_axis("variable").to_csv(OUTPUT_DIR / "measurement_holdout_balance.csv")
    pd.DataFrame({"customer_id": ids, "measurement_holdout": holdout.astype(int)}).to_csv(OUTPUT_DIR / "measurement_holdout.csv", index=False)

    costs = SegmentCost().fit(e, e.t.to_numpy(), e.promo_cost_14d.to_numpy()).predict(j)
    model, acts, sub, checks, spend = run_policy(selected, e, j, holdout, costs, num, cat)
    simple = selected if model.complexity in ("constant", "none") else "Random_60pct_FREE_SHIP"
    cands = {"candidate_simple": simple, "candidate_personalized": personalized}
    results = {selected: (model, acts, sub)}
    for label, pol in cands.items():
        if pol not in results:
            m_, a_, s_, _, _ = run_policy(pol, e, j, holdout, costs, num, cat)
            results[pol] = (m_, a_, s_)
        results[pol][2].to_csv(FINAL / f"policy_submission_{label}.csv", index=False)
        action_value_frame(results[pol][0], j, ids).to_csv(OUTPUT_DIR / f"july_action_values_{label}.csv", index=False)
    sub.to_csv(ROOT / "policy_submission.csv", index=False)
    sub.to_csv(OUTPUT_DIR / "policy_submission.csv", index=False)
    pd.DataFrame({"customer_id": ids, "measurement_holdout": holdout.astype(int), "is_member": j.is_member,
                  "zone_group": j.zone_group, "recommended_action": sub.recommended_action}).to_csv(OUTPUT_DIR / "july_policy_detail.csv", index=False)

    # referee comparison of July policies (projections, July outcomes do not exist)
    mix = hist[(hist.assignment_source == "business_rule") & (hist.t > 0)].t.value_counts(normalize=True).to_dict()
    arm = math.floor(MAX_OFFER_SHARE * n) / n
    pi = {f"Selected: {selected}": np.eye(4)[acts],
          f"Candidate personalized: {personalized}": np.eye(4)[results[personalized][1]],
          "Previous official submission (pre-feedback)": np.eye(4)[current.set_index("customer_id").recommended_action.reindex(ids).map(A_INDEX).to_numpy(int)],
          "Team T-learner submission": np.eye(4)[prev_actions(DATA_DIR / "prev_tlearner_policy_submission.csv", ids)],
          "Team two-part submission": np.eye(4)[prev_actions(DATA_DIR / "prev_two_part_policy_submission.csv", ids)],
          "Random 60% FREE_SHIP (expected)": B.random_free_ship(n, arm),
          "ALL_NO_OFFER (required)": B.all_no_offer(n),
          "Propensity_PCT10 (required)": np.eye(4)[B.propensity_pct10(prop, costs[:, 1], BUDGET, holdout)],
          "Historical_mix (required)": B.historical_mix(n, mix, arm)}
    referees = {"R1_segment_cells": raw_cell_effects(e, j, ["is_member", "zone_group"]),
                "R2_fine_cells": raw_cell_effects(e, j, ["is_member", "shipping_zone", "customer_tier"]),
                "R3_team_T_learner_model": prev_values(DATA_DIR / "prev_tlearner_july_action_values.csv", ids),
                "R4_team_two_part_model": prev_values(DATA_DIR / "prev_two_part_july_action_values.csv", ids)}
    comp = pd.DataFrame([dict(policy=p, **{a: v[:, i].sum() for i, a in enumerate(ACTIONS)}, expected_promo_spend=(v * costs).sum(),
                              **{r: (v * val).sum() for r, val in referees.items()}) for p, v in pi.items()]).set_index("policy")
    comp["average_of_referees"] = comp[list(referees)].mean(axis=1)
    comp.to_csv(OUTPUT_DIR / "july_policy_comparison.csv")

    changed = sub.merge(current, on="customer_id", suffixes=("", "_prev"))
    n_changed = int((changed.recommended_action != changed.recommended_action_prev).sum())
    offered = acts > 0
    summ = pd.DataFrame([
        ("selected_policy", selected, ""), ("selection_outcome", decision.outcome, ""),
        ("scoring_cutoff (features <= this)", POLICY_AS_OF_TS, "June 20 = scoring cutoff"),
        ("campaign_send_ts", CAMPAIGN_SEND_TS, "June 27 = send date; a July outcome window would start here"),
        ("MILP status", "optimal", "scipy HiGHS; allocate() raises unless optimal"),
        ("customers", n, ""), *[(f"n_{a}", int((acts == i).sum()), "") for i, a in enumerate(ACTIONS)],
        ("expected_incremental_ncm_model", round(float(sub.estimated_incremental_ncm.sum()), 2), "selected model's own estimate"),
        ("expected_incremental_ncm_average_of_referees", round(float(comp.iloc[0].average_of_referees), 2), "R1-R4 average"),
        ("expected_promo_cost", round(spend, 2), f"budget {BUDGET:,.0f}; utilization {spend / BUDGET:.2%}"),
        ("offer_share", round(offered.mean(), 4), f"cap {MAX_OFFER_SHARE:.0%}; utilization {offered.sum() / math.floor(MAX_OFFER_SHARE * n):.1%}"),
        ("pct20_share_of_offers", round((acts == 2).sum() / max(offered.sum(), 1), 4), f"cap {MAX_PCT20_SHARE_OF_OFFERS:.0%}"),
        ("measurement_holdout", int(holdout.sum()), f"{holdout.mean():.2%} (min {HOLDOUT_SHARE:.0%}); random, stratified, reserved before MILP"),
        ("all_constraints_pass", all(checks.values()), str(checks)),
        ("official_submission_changed_vs_previous", n_changed > 0, f"{n_changed} customers changed action"),
        ("candidate_simple", simple, "outputs/final/policy_submission_candidate_simple.csv"),
        ("candidate_personalized", personalized, "outputs/final/policy_submission_candidate_personalized.csv")],
        columns=["metric", "value", "note"])
    summ.to_csv(OUTPUT_DIR / "final_policy_summary.csv", index=False)

    mixes = pd.DataFrame({"Selected": pd.Series(np.array(ACTIONS)[acts]).value_counts(),
                          "Personalized candidate": pd.Series(np.array(ACTIONS)[results[personalized][1]]).value_counts(),
                          "Previous submission": current.recommended_action.value_counts()}).reindex(ACTIONS).fillna(0)
    ax = mixes.T.plot.barh(stacked=True, color=["#c3c2b7", "#eb6834", "#1baf7a", "#2a78d6"], figsize=(8, 2.8), width=0.6)
    ax.set_xlabel("July customers"); ax.set_title(f"Final July action mix (selected: {selected})", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.3)); ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(FIG / "final_july_action_mix.png", dpi=130); plt.close()
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120)
    print(summ.to_string(index=False)); print(bal.round(3).to_string()); print(comp.round(0).to_string())


if __name__ == "__main__":
    main()
