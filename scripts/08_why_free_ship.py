"""Why personalized policies struggle to beat a simple FREE_SHIP policy.

1 Average treatment economics (randomized difference in means, by action and campaign)
2 Sample size and the minimum detectable effect per campaign x action
3 Outcome sparsity / noise of ncm_14d
4 Treatment heterogeneity: spread of predicted FREE_SHIP uplift, and whether the predicted top half
  shows a larger realized FREE_SHIP effect than the bottom half in the held-out campaign
5 Rank stability: predicted FREE_SHIP uplift on CP07 rows, across models and across training windows
6 Simple segments: FREE_SHIP effect early (CP01-05) vs late (CP06-07)
Requires outputs/backtest_effects.parquet (01_backtest.py).
Outputs: outputs/why_*.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uplift.config import ACTIONS, OUTPUT_DIR
from uplift.data import feature_lists, load_exploration
from uplift.models import build

ML = ["S_learner", "T_learner", "X_learner", "DR_learner", "Causal_forest", "Team_T_learner_XGB", "Team_two_part_XGB"]


def diff(g, a=3):
    ya, y0 = g.ncm_14d[g.t == a], g.ncm_14d[g.t == 0]
    d = ya.mean() - y0.mean(); se = np.sqrt(ya.var() / len(ya) + y0.var() / len(y0))
    return pd.Series(dict(effect=d, se=se, ci_low=d - 1.96 * se, ci_high=d + 1.96 * se, t_stat=d / se, n_treated=len(ya), n_control=len(y0)))


def main():
    e = load_exploration()
    pd.set_option("display.width", 250)
    # 1 average economics
    ate = pd.concat([diff(e, a).rename(ACTIONS[a]) for a in (1, 2, 3)], axis=1).T
    by_c = pd.DataFrame({ACTIONS[a]: e.groupby("campaign_id").apply(lambda g: diff(g, a).effect, include_groups=False) for a in (1, 2, 3)})
    ate.to_csv(OUTPUT_DIR / "why_ate_by_action.csv"); by_c.to_csv(OUTPUT_DIR / "why_ate_by_campaign.csv")
    print("1. Randomized ATE (all exploration):\n", ate.round(2).to_string(), "\n", by_c.round(2).to_string())
    # 2 sample size + MDE (80% power, 5% two-sided) for one campaign x action contrast
    sd = e.ncm_14d.std()
    n = e.groupby(["campaign_id", "offer_type"]).size().unstack()
    size = pd.DataFrame({"total_exploration_rows": [len(e)], **{f"rows_{a}": [int((e.offer_type == a).sum()) for a in ACTIONS][i:i + 1] for i, a in enumerate(ACTIONS)},
                         "median_rows_per_campaign_x_action": [float(n.stack().median())], "ncm_sd": [sd],
                         "mde_one_campaign_action_vs_control": [2.8 * sd * np.sqrt(2 / n.stack().median())],
                         "mde_pooled_action_vs_control": [2.8 * sd * np.sqrt(2 / (len(e) / 4))],
                         "mde_half_sample_subgroup_contrast": [2.8 * sd * np.sqrt(4 / (len(e) / 4))]})
    n.to_csv(OUTPUT_DIR / "why_sample_by_campaign_action.csv"); size.T.rename(columns={0: "value"}).to_csv(OUTPUT_DIR / "why_sample_size.csv")
    print("\n2. Sample size:\n", size.T.round(2).to_string())
    # 3 sparsity
    nz = e.ncm_14d[e.ncm_14d != 0]
    sp = pd.Series({"share_ncm_zero": (e.ncm_14d == 0).mean(), "n_nonzero": len(nz), "nonzero_mean": nz.mean(), "nonzero_sd": nz.std(),
                    "nonzero_p5": nz.quantile(.05), "nonzero_p50": nz.median(), "nonzero_p95": nz.quantile(.95),
                    "nonzero_min": nz.min(), "nonzero_max": nz.max(), "share_nonzero_negative": (nz < 0).mean()})
    sp.to_csv(OUTPUT_DIR / "why_outcome_sparsity.csv", header=["value"])
    print("\n3. Outcome sparsity:\n", sp.round(3).to_string())
    # 4 heterogeneity + replication of predicted top vs bottom halves in the held-out campaign
    eff = pd.read_parquet(OUTPUT_DIR / "backtest_effects.parquet")
    rows = []
    for (pol, c), g in eff[eff.policy.isin(ML + ["Segment_FS_only (recommended)"])].groupby(["policy", "campaign_id"]):
        te = e[e.campaign_id == c].merge(g[["customer_id", "effect_FREE_SHIP"]], on="customer_id").sample(frac=1, random_state=0)
        top = te.effect_FREE_SHIP.rank(method="first") > len(te) / 2   # ties split at random
        dt, db = diff(te[top]), diff(te[~top])
        rows.append(dict(policy=pol, campaign=c, predicted_sd=g.effect_FREE_SHIP.std(), predicted_p10=g.effect_FREE_SHIP.quantile(.1),
                         predicted_p90=g.effect_FREE_SHIP.quantile(.9), realized_top_half=dt.effect, realized_bottom_half=db.effect,
                         realized_top_minus_bottom=dt.effect - db.effect, se_top_minus_bottom=np.hypot(dt.se, db.se)))
    het = pd.DataFrame(rows)
    het.to_csv(OUTPUT_DIR / "why_heterogeneity_replication.csv", index=False)
    summ = het.groupby("policy").agg(predicted_sd=("predicted_sd", "mean"), mean_top_minus_bottom=("realized_top_minus_bottom", "mean"),
                                     campaigns_top_beats_bottom=("realized_top_minus_bottom", lambda s: int((s > 0).sum())),
                                     typical_se=("se_top_minus_bottom", "mean"))
    print("\n4. Predicted FREE_SHIP uplift spread and realized top-vs-bottom replication:\n", summ.round(2).to_string())
    # 5 rank stability on CP07 rows: across models, and across training windows (CP01-05 vs CP01-06)
    num, cat = feature_lists()
    cp7 = e[e.campaign_id == "CP07"].reset_index(drop=True)
    preds = {}
    for name in ML:
        for end in ("CP06", "CP07"):
            tr = e[e.campaign_id < end].reset_index(drop=True)
            preds[(name, end)] = build(name, num, cat).fit(tr, tr.t.to_numpy(), tr.ncm_14d.to_numpy(float)).estimate_effects(cp7)[:, 3]
    over_time = pd.DataFrame([dict(model=m, spearman_train_CP01_05_vs_CP01_06=spearmanr(preds[(m, "CP06")], preds[(m, "CP07")])[0]) for m in ML])
    across = pd.DataFrame([[spearmanr(preds[(a, "CP07")], preds[(b, "CP07")])[0] for b in ML] for a in ML], index=ML, columns=ML)
    over_time.to_csv(OUTPUT_DIR / "why_rank_stability_over_time.csv", index=False); across.to_csv(OUTPUT_DIR / "why_rank_stability_across_models.csv")
    off = across.where(~np.eye(len(ML), dtype=bool)).stack()
    print("\n5. Rank stability of predicted FREE_SHIP uplift on CP07 rows:\n", over_time.round(2).to_string(index=False),
          f"\n   across models: median Spearman {off.median():.2f} (range {off.min():.2f} to {off.max():.2f})")
    # 6 simple segments early vs late
    e["recent_web_30d"] = (e.sessions_30d > 0).map({True: "web_30d", False: "no_web_30d"})
    rows = []
    for var in ["is_member", "shipping_zone", "customer_tier", "recent_web_30d"]:
        for lvl, g in e.groupby(var):
            a, b = diff(g[g.campaign_id <= "CP05"]), diff(g[g.campaign_id >= "CP06"])
            rows.append(dict(variable=var, level=str(lvl), effect_CP01_05=a.effect, t_CP01_05=a.t_stat, effect_CP06_07=b.effect,
                             t_CP06_07=b.t_stat, same_sign=bool(np.sign(a.effect) == np.sign(b.effect)), n=len(g)))
    seg = pd.DataFrame(rows)
    seg.to_csv(OUTPUT_DIR / "why_simple_segment_effects.csv", index=False)
    print("\n6. Simple-segment FREE_SHIP effects, early vs late:\n", seg.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
