"""Validate the two-part model's 0.5 blending weight (Walmart: keep the simple specification unless
tuning shows a meaningful, stable gain in POLICY VALUE).

Pre-specified grid BLEND_GRID. Selection uses validation campaigns CP04-CP06 only (each trained on the
campaigns before it); CP07 is never used to choose and is shown only as a post-selection check.
Promotion rule: a weight replaces 0.5 only if it beats 0.5 in every validation campaign AND its pooled
paired gain over 0.5 has a 95% CI lower bound > 0. RMSE is reported but never used to choose.
Requires outputs/backtest_pseudo_outcomes.parquet (01_backtest.py).
Outputs: outputs/blending_weight_validation.csv, blending_weight_decision.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uplift.allocation import SegmentCost, allocate
from uplift.config import ACTIONS, BLEND_GRID, OUTPUT_DIR, TWO_PART_BLEND
from uplift.data import feature_lists, load_exploration
from uplift.evaluation import cluster_bootstrap, expected_policy, policy_value, prediction_diagnostics
from uplift.models.team import TeamTwoPartXGB

VALIDATION, CHECK = ["CP04", "CP05", "CP06"], "CP07"


def main():
    num, cat = feature_lists()
    e = load_exploration()
    q_all = pd.read_parquet(OUTPUT_DIR / "backtest_pseudo_outcomes.parquet")
    rows, scores = [], {w: [] for w in BLEND_GRID}
    for c in VALIDATION + [CHECK]:
        tr, te = e[e.campaign_id < c].reset_index(drop=True), e[e.campaign_id == c].reset_index(drop=True)
        qc = q_all[q_all.campaign_id == c].set_index("customer_id").loc[te.customer_id]
        Q = qc[[f"q_{a}" for a in ACTIONS]].to_numpy()
        costs = SegmentCost().fit(tr, tr.t.to_numpy(), tr.promo_cost_14d.to_numpy()).predict(te)
        for w in BLEND_GRID:
            m = TeamTwoPartXGB(num, cat, blend=w).fit(tr, tr.t.to_numpy(), tr.ncm_14d.to_numpy(float))
            eff = m.predict_effects(te)
            s = policy_value(expected_policy(eff, allocate(eff, costs, n_reference=2776)), Q) - Q[:, 0]
            d = prediction_diagnostics(m.predict_action_values(te), te.t.to_numpy(), te.ncm_14d.to_numpy(float), te.purchase_14d.to_numpy())
            rows.append(dict(campaign=c, blend=w, policy_value=s.mean(), rmse=d["rmse"], mae=d["mae"]))
            if c in VALIDATION:
                scores[w].append(pd.DataFrame({"campaign": c, "customer_id": te.customer_id, "s": s}))
        print(f"done {c}", flush=True)
    r = pd.DataFrame(rows)
    wide = r.pivot(index="blend", columns="campaign", values="policy_value")
    stacked = {w: pd.concat(f).sort_values(["campaign", "customer_id"]) for w, f in scores.items()}
    cust = stacked[TWO_PART_BLEND].customer_id.to_numpy()
    boot = cluster_bootstrap({str(w): f.s.to_numpy() for w, f in stacked.items()}, cust, str(TWO_PART_BLEND)).set_index("policy")
    val = pd.DataFrame({"blend": BLEND_GRID,
                        **{f"{c}_value": wide.loc[BLEND_GRID, c].to_numpy() for c in VALIDATION},
                        "validation_mean_value": wide.loc[BLEND_GRID, VALIDATION].mean(axis=1).to_numpy(),
                        "gain_vs_0.5": [boot.loc[str(w), "diff_vs_reference"] for w in BLEND_GRID],
                        "gain_ci_low": [boot.loc[str(w), "diff_ci_low"] for w in BLEND_GRID],
                        "gain_ci_high": [boot.loc[str(w), "diff_ci_high"] for w in BLEND_GRID],
                        "beats_0.5_in_all_validation_campaigns": [bool((wide.loc[w, VALIDATION] > wide.loc[TWO_PART_BLEND, VALIDATION]).all())
                                                                  if w != TWO_PART_BLEND else False for w in BLEND_GRID],
                        "validation_rmse": r[r.campaign.isin(VALIDATION)].groupby("blend").rmse.mean().loc[BLEND_GRID].to_numpy(),
                        f"{CHECK}_value_post_selection_check_only": wide.loc[BLEND_GRID, CHECK].to_numpy()})
    val.to_csv(OUTPUT_DIR / "blending_weight_validation.csv", index=False)
    cand = val[val.blend != TWO_PART_BLEND].sort_values("validation_mean_value", ascending=False).iloc[0]
    promote = bool(cand["beats_0.5_in_all_validation_campaigns"] and cand.gain_ci_low > 0)
    chosen = float(cand.blend) if promote else TWO_PART_BLEND
    why = (f"{cand.blend} beats 0.5 in all validation campaigns with a significant pooled gain" if promote else
           f"best alternative ({cand.blend}) gains {cand['gain_vs_0.5']:+.2f}/customer (95% CI {cand.gain_ci_low:+.2f} to {cand.gain_ci_high:+.2f})"
           f"{'' if cand['beats_0.5_in_all_validation_campaigns'] else ' and does not beat 0.5 in every validation campaign'}; "
           "improvement is small/unstable/inconclusive, so the simpler default 0.5 is retained")
    dec = pd.DataFrame([dict(blending_weight_selected=chosen, reason=why, policy_value_difference=float(cand["gain_vs_0.5"]),
                             best_alternative=float(cand.blend), selection_campaigns="CP04-CP06 (CP07 untouched)")])
    dec.to_csv(OUTPUT_DIR / "blending_weight_decision.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 200)
    print(val.round(3).to_string(index=False)); print(dec.to_string(index=False))


if __name__ == "__main__":
    main()
