"""Rolling held-out backtest: every model and baseline, scored by DR incremental policy value.

For each test campaign in CP04..CP07: fit on all earlier campaigns (randomized exploration rows),
allocate under the official constraints, score on the test campaign's randomized rows. Policies that
fill tied slots at random (segment / constant models, random FREE_SHIP) are scored at their expected
value (uplift.evaluation.expected_policy), never one lucky recipient draw.
Outputs: outputs/backtest_by_campaign.csv, backtest_pooled.csv, backtest_cold_start.csv,
         backtest_action_mix.csv, backtest_scores.parquet, backtest_recommended_vs_each.csv,
         model_comparison_by_campaign.csv, model_prediction_diagnostics.csv,
         backtest_pseudo_outcomes.parquet, backtest_effects.parquet
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uplift import baselines as B
from uplift.allocation import SegmentCost, allocate, check_constraints
from uplift.config import ACTIONS, BACKTEST_CAMPAIGNS, MAX_OFFER_SHARE, OUTPUT_DIR
from uplift.data import feature_lists, load_history
from uplift.evaluation import (bootstrap_mean_ci, cluster_bootstrap, dr_pseudo_outcomes, expected_policy,
                               hajek_value, nuisance_outcomes, one_hot, policy_value, prediction_diagnostics)
from uplift.models import REGISTRY, build

N_JULY = 2776
REFERENCE = "Random_60pct_FREE_SHIP"


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    num, cat = feature_lists()
    hist = load_history()
    expl = hist[hist.assignment_source == "exploration"].reset_index(drop=True)
    rows, score_frames, mix_rows, q_frames, eff_frames, diag_rows = [], [], [], [], [], []
    for test_c in BACKTEST_CAMPAIGNS:
        tr = expl[expl.campaign_id < test_c].reset_index(drop=True)
        te = expl[expl.campaign_id == test_c].reset_index(drop=True)
        tr_all = hist[hist.campaign_id < test_c]
        y, t = te.ncm_14d.to_numpy(float), te.t.to_numpy()
        mu = nuisance_outcomes(tr, te, num, cat)
        q = dr_pseudo_outcomes(y, t, mu)
        q_frames.append(pd.DataFrame({"campaign_id": test_c, "customer_id": te.customer_id, "t": t, "ncm_14d": y,
                                      **{f"q_{a}": q[:, i] for i, a in enumerate(ACTIONS)}}))
        costs = SegmentCost().fit(tr, tr.t.to_numpy(), tr.promo_cost_14d.to_numpy()).predict(te)
        n = len(te)
        policies = {"ALL_NO_OFFER": B.all_no_offer(n), REFERENCE: B.random_free_ship(n)}
        single_draw = {}
        mix = (tr_all[(tr_all.assignment_source == "business_rule") & (tr_all.t > 0)]
               .t.value_counts(normalize=True).to_dict())
        policies["Historical_mix (required baseline)"] = B.historical_mix(n, mix)
        prop = B.fit_propensity(tr_all, num, cat).predict_proba(te[num + cat])[:, 1]
        policies["Propensity_PCT10 (required baseline)"] = one_hot(
            B.propensity_pct10(prop, costs[:, 1], 62_000 * n / N_JULY))
        for name in REGISTRY:
            t0 = time.time()
            model = build(name, num, cat).fit(tr, tr.t.to_numpy(), tr.ncm_14d.to_numpy(float))
            eff = model.predict_effects(te)
            acts = allocate(eff, costs, n_reference=N_JULY)
            ok, _ = check_constraints(acts, costs, None, n_reference=N_JULY)
            assert all(ok.values()), (name, ok)
            policies[name] = expected_policy(eff, acts)
            single_draw[name] = one_hot(acts)
            mu_hat = model.predict_action_values(te)
            diag_rows.append(dict(campaign_id=test_c, policy=name, complexity=model.complexity,
                                  **prediction_diagnostics(mu_hat, t, y, te.purchase_14d.to_numpy())))
            est = model.estimate_effects(te)
            eff_frames.append(pd.DataFrame({"campaign_id": test_c, "policy": name, "customer_id": te.customer_id,
                                            **{f"effect_{a}": est[:, i] for i, a in enumerate(ACTIONS) if i}}))
            print(f"  {test_c} {name:32s} {time.time() - t0:5.1f}s", flush=True)
        ref_s = policy_value(policies[REFERENCE], q) - q[:, 0]
        for name, pi in policies.items():
            s = policy_value(pi, q) - q[:, 0]
            lo, hi = bootstrap_mean_ci(s)
            dlo, dhi = bootstrap_mean_ci(s - ref_s)
            score_frames.append(pd.DataFrame({"campaign_id": test_c, "policy": name,
                                              "customer_id": te.customer_id, "score": s,
                                              "cold_start": (te.prior_emails_delivered == 0).to_numpy()}))
            rows.append(dict(heldout_campaign=test_c, model_or_policy=name, n_customers=n,
                             estimated_policy_ncm_per_customer=policy_value(pi, q).mean(),
                             incremental_policy_value_vs_NO_OFFER=s.mean(),
                             incremental_policy_value_vs_random_FREE_SHIP=(s - ref_s).mean(),
                             confidence_interval_lower=lo, confidence_interval_upper=hi,
                             vs_random_FS_ci_lower=dlo, vs_random_FS_ci_upper=dhi,
                             hajek_incremental_vs_NO_OFFER=hajek_value(pi, y, t) - hajek_value(B.all_no_offer(n), y, t),
                             single_draw_value_vs_NO_OFFER=(policy_value(single_draw[name], q) - q[:, 0]).mean()
                             if name in single_draw else s.mean()))
            mix_rows.append(dict(campaign_id=test_c, policy=name, **{a: pi[:, i].mean() for i, a in enumerate(ACTIONS)}))
        print(f"done {test_c}", flush=True)

    comp = pd.DataFrame(rows)
    comp.to_csv(OUTPUT_DIR / "model_comparison_by_campaign.csv", index=False)
    pd.concat(q_frames, ignore_index=True).to_parquet(OUTPUT_DIR / "backtest_pseudo_outcomes.parquet", index=False)
    pd.concat(eff_frames, ignore_index=True).to_parquet(OUTPUT_DIR / "backtest_effects.parquet", index=False)
    diag = pd.DataFrame(diag_rows)
    diag.to_csv(OUTPUT_DIR / "model_prediction_diagnostics.csv", index=False)
    scores = pd.concat(score_frames, ignore_index=True)
    scores.to_parquet(OUTPUT_DIR / "backtest_scores.parquet", index=False)
    by_c = comp.pivot(index="model_or_policy", columns="heldout_campaign", values="incremental_policy_value_vs_NO_OFFER").rename_axis("policy")
    wins = (by_c.gt(by_c.loc[REFERENCE], axis=1)).sum(axis=1).rename("campaigns_beating_random_FS")

    def pooled(frame):
        wide = {p: g.sort_values(["campaign_id", "customer_id"]).score.to_numpy()
                for p, g in frame.groupby("policy")}
        cust = frame[frame.policy == REFERENCE].sort_values(["campaign_id", "customer_id"]).customer_id
        return cluster_bootstrap(wide, cust.to_numpy(), REFERENCE).set_index("policy")

    pooled_all = pooled(scores).join(by_c).join(wins).sort_values("value_per_customer", ascending=False)
    pooled_cold = pooled(scores[scores.cold_start]).sort_values("value_per_customer", ascending=False)
    pooled_all.to_csv(OUTPUT_DIR / "backtest_pooled.csv")
    rec = "Segment_FS_only (recommended)"
    srt = scores.sort_values(["campaign_id", "customer_id"])
    wide = {p: g.score.to_numpy() for p, g in srt.groupby("policy")}
    cust = srt[srt.policy == rec].customer_id.to_numpy()
    paired = cluster_bootstrap({p: wide[rec] - v for p, v in wide.items() if p != rec} | {"_zero": wide[rec] * 0},
                               cust, "_zero")
    paired = paired[paired.policy != "_zero"].rename(columns={"value_per_customer": "recommended_minus_policy"})[
        ["policy", "recommended_minus_policy", "ci_low", "ci_high", "prob_beats_reference"]].rename(
        columns={"prob_beats_reference": "prob_recommended_better"})
    paired.to_csv(OUTPUT_DIR / "backtest_recommended_vs_each.csv", index=False)
    by_c.to_csv(OUTPUT_DIR / "backtest_by_campaign.csv")
    pooled_cold.to_csv(OUTPUT_DIR / "backtest_cold_start.csv")
    pd.DataFrame(mix_rows).groupby("policy").mean(numeric_only=True).to_csv(OUTPUT_DIR / "backtest_action_mix.csv")
    pd.set_option("display.width", 250)
    print(pooled_all.round(2).to_string())
    print("\nPrediction diagnostics (supporting only), pooled over CP04-CP07:")
    print(diag.groupby("policy")[["rmse", "mae", "purchase_average_precision", "purchase_recall_at_k"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
