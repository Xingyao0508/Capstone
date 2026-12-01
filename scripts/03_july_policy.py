"""Fit the recommended model on all randomized history, allocate July, write the
submission, and compare against the required baselines and the team's two
earlier July submissions.

Because July outcomes do not exist, July dollar figures are projections. To avoid
grading each policy with its own model, every July policy is valued under four
"referees" (sources of per-customer x action incremental NCM):
  R1 segment cells      raw randomized effect per is_member x zone_group cell (unshrunk)
  R2 fine cells         raw randomized effect per is_member x shipping_zone x customer_tier
  R3 team T-learner     the T-learner's own July predictions (Capstone repo outputs)
  R4 team two-part      the two-part model's own July predictions (PromoPilot run)
Outputs: policy_submission.csv (repo root + outputs/), outputs/july_*.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uplift import baselines as B
from uplift.allocation import SegmentCost, allocate, check_constraints, stratified_holdout
from uplift.config import ACTIONS, A_INDEX, BUDGET, DATA_DIR, OUTPUT_DIR, ROOT
from uplift.data import feature_lists, load_history, load_july
from uplift.models import build

MODEL = "Segment_FS_only (recommended)"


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
    s = pd.read_csv(path).set_index("customer_id").recommended_action.reindex(ids)
    return s.map(A_INDEX).to_numpy(int)


def main():
    num, cat = feature_lists()
    hist = load_history()
    e = hist[hist.assignment_source == "exploration"].reset_index(drop=True)
    j = load_july().sort_values("customer_id").reset_index(drop=True)
    ids = j.customer_id.to_numpy()
    n = len(j)

    model = build(MODEL, num, cat).fit(e, e.t.to_numpy(), e.ncm_14d.to_numpy(float))
    model.table_.to_csv(OUTPUT_DIR / "july_segment_effect_table.csv", index=False)
    effects = model.predict_effects(j)
    costs = SegmentCost().fit(e, e.t.to_numpy(), e.promo_cost_14d.to_numpy()).predict(j)
    holdout = stratified_holdout(j)
    acts = allocate(effects, costs, holdout=holdout)
    checks, spend = check_constraints(acts, costs, holdout)
    assert all(checks.values()), checks

    fin = np.where(np.isfinite(effects), effects, 0.0)
    sub = pd.DataFrame({"customer_id": ids, "recommended_action": np.array(ACTIONS)[acts],
                        "estimated_incremental_ncm": fin[np.arange(n), acts].round(4),
                        "estimated_promo_cost": costs[np.arange(n), acts].round(4)})
    assert list(sub.columns) == ["customer_id", "recommended_action", "estimated_incremental_ncm", "estimated_promo_cost"]
    assert sub.customer_id.is_unique and len(sub) == 2776
    sub.to_csv(ROOT / "policy_submission.csv", index=False)
    sub.to_csv(OUTPUT_DIR / "policy_submission.csv", index=False)
    pd.DataFrame({"customer_id": ids, "measurement_holdout": holdout.astype(int),
                  "is_member": j.is_member, "zone_group": j.zone_group,
                  "recommended_action": sub.recommended_action}).to_csv(OUTPUT_DIR / "july_policy_detail.csv", index=False)

    # ---- comparisons -------------------------------------------------------
    prop = B.fit_propensity(hist, num, cat).predict_proba(j[num + cat])[:, 1]
    mix = hist[(hist.assignment_source == "business_rule") & (hist.t > 0)].t.value_counts(normalize=True).to_dict()
    policy_arm_share = 1665 / n
    pi = {
        "This repo: Segment_FS_only": np.eye(4)[acts],
        "Team T-learner submission": np.eye(4)[prev_actions(DATA_DIR / "prev_tlearner_policy_submission.csv", ids)],
        "Team two-part submission": np.eye(4)[prev_actions(DATA_DIR / "prev_two_part_policy_submission.csv", ids)],
        "Random 60% FREE_SHIP": B.random_free_ship(n, policy_arm_share),
        "ALL_NO_OFFER (required)": B.all_no_offer(n),
        "Propensity_PCT10 (required)": np.eye(4)[B.propensity_pct10(prop, costs[:, 1], BUDGET, holdout)],
        "Historical_mix (required)": B.historical_mix(n, mix, policy_arm_share),
    }
    referees = {
        "R1_segment_cells": raw_cell_effects(e, j, ["is_member", "zone_group"]),
        "R2_fine_cells": raw_cell_effects(e, j, ["is_member", "shipping_zone", "customer_tier"]),
        "R3_team_T_learner_model": prev_values(DATA_DIR / "prev_tlearner_july_action_values.csv", ids),
        "R4_team_two_part_model": prev_values(DATA_DIR / "prev_two_part_july_action_values.csv", ids),
    }
    rows = []
    for pname, p in pi.items():
        r = dict(policy=pname, NO_OFFER=p[:, 0].sum(), PCT_10=p[:, 1].sum(), PCT_20=p[:, 2].sum(),
                 FREE_SHIP=p[:, 3].sum(), expected_promo_spend=(p * costs).sum())
        for rn, val in referees.items():
            r[rn] = (p * val).sum()
        rows.append(r)
    comp = pd.DataFrame(rows).set_index("policy")
    comp["average_of_referees"] = comp[list(referees)].mean(1)
    comp.to_csv(OUTPUT_DIR / "july_policy_comparison.csv")

    seg = (pd.DataFrame({"is_member": j.is_member, "zone_group": j.zone_group, "action": sub.recommended_action,
                         "holdout": holdout})
           .groupby(["is_member", "zone_group"])
           .agg(customers=("action", "size"), free_ship=("action", lambda s: (s == "FREE_SHIP").sum()),
                holdout=("holdout", "sum")))
    seg.to_csv(OUTPUT_DIR / "july_allocation_by_segment.csv")
    pd.set_option("display.width", 250)
    print("Constraint checks:", checks, f"spend=${spend:,.2f}")
    print(sub.recommended_action.value_counts().to_string())
    print(f"Projected incremental NCM (own model, shrunk): ${sub.estimated_incremental_ncm.sum():,.0f}")
    print(seg.to_string())
    print(comp.round(0).to_string())


if __name__ == "__main__":
    main()
