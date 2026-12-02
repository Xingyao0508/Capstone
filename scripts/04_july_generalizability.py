"""Does what works on historical customers carry over to the July population?

1. Adversarial validation: how separable are historical exploration rows from July
   customers, and which features cause the shift?
2. July-like history: rows with no prior campaign email AND no order in the last
   90 days (true of every July customer). Re-check the segment effects and the
   backtest policy values on those rows only.
3. Stability over time: the FREE_SHIP effect by campaign, overall and in the
   target segment.
Outputs: outputs/july_adversarial_validation.csv, july_like_segment_effects.csv,
         july_like_backtest.csv, free_ship_effect_by_campaign.csv
Requires outputs/backtest_scores.parquet (run 01_backtest.py first).
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uplift.config import OUTPUT_DIR
from uplift.data import feature_lists, load_exploration, load_july
from uplift.evaluation import cluster_bootstrap
from uplift.models.meta import preprocessor

STRUCTURAL = ["prior_emails_delivered", "prior_email_opens", "prior_email_clicks", "historical_open_rate",
              "historical_click_rate", "days_since_last_email_open", "days_since_last_email_click",
              "prior_offer_redemption_rate", "orders_30d", "orders_90d", "gross_revenue_90d", "net_revenue_90d",
              "avg_order_value_90d", "discount_amount_90d", "cogs_90d", "shipping_revenue_90d",
              "shipping_cost_90d", "historical_ncm_90d", "returns_90d", "refund_amount_90d",
              "units_purchased_90d", "distinct_products_90d", "distinct_categories_90d", "top_purchase_category_90d"]


def adversarial(e, j, num, cat):
    rows, imp = [], None
    sets = {"all 43 features": (num, cat),
            "excluding email/offer history and 90-day purchase features":
                ([c for c in num if c not in STRUCTURAL], [c for c in cat if c not in STRUCTURAL]),
            "segment variables only (is_member, zone)": (["is_member"], ["zone_group"])}
    for name, (n_, c_) in sets.items():
        X = pd.concat([e[n_ + c_], j[n_ + c_]], ignore_index=True)
        y = np.r_[np.zeros(len(e)), np.ones(len(j))]
        Z = preprocessor(n_, c_).fit_transform(X)
        clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, verbose=-1, random_state=0)
        p = cross_val_predict(clf, Z, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
        rows.append(dict(feature_set=name, auc=roc_auc_score(y, p)))
        if name.startswith("excluding"):
            pre = preprocessor(n_, c_).fit(X)
            fit = clf.fit(pre.transform(X), y)
            imp = (pd.Series(fit.booster_.feature_importance("gain"), index=pre.get_feature_names_out())
                   .sort_values(ascending=False).head(8) / fit.booster_.feature_importance("gain").sum())
    return pd.DataFrame(rows), imp


def fs_effect(g):
    y0, y3 = g.ncm_14d[g.t == 0], g.ncm_14d[g.t == 3]
    d = y3.mean() - y0.mean()
    return pd.Series(dict(n=len(g), free_ship_effect=d, t_stat=d / np.sqrt(y3.var() / len(y3) + y0.var() / len(y0))))


def main():
    num, cat = feature_lists()
    e, j = load_exploration(), load_july()
    e["july_like"] = (e.prior_emails_delivered == 0) & (e.orders_90d == 0)
    e["target_segment"] = np.where((e.is_member == 0) & (e.zone_group == "Z12"), "non-member Z12", "other")
    pd.set_option("display.width", 250)

    adv, imp = adversarial(e, j, num, cat)
    adv.to_csv(OUTPUT_DIR / "july_adversarial_validation.csv", index=False)
    print("1. Adversarial validation (AUC 0.5 = indistinguishable):")
    print(adv.round(3).to_string(index=False))
    print("   remaining shift drivers (gain share):", imp.round(3).to_dict())

    seg = e.groupby(["july_like", "is_member", "zone_group"]).apply(fs_effect, include_groups=False).reset_index()
    seg.to_csv(OUTPUT_DIR / "july_like_segment_effects.csv", index=False)
    print("\n2a. FREE_SHIP effect by segment, July-like rows vs other rows:")
    print(seg.round(2).to_string(index=False))

    s = pd.read_parquet(OUTPUT_DIR / "backtest_scores.parquet")
    flags = e[["campaign_id", "customer_id", "july_like"]]
    s = s.merge(flags, on=["campaign_id", "customer_id"], how="left", validate="many_to_one")
    s = s[s.july_like].sort_values(["policy", "campaign_id", "customer_id"])
    keep = ["Segment_FS_only (recommended)", "Random_60pct_FREE_SHIP", "Constant_ATE", "Team_two_part_XGB",
            "Team_T_learner_XGB", "DR_learner", "Causal_forest", "Propensity_PCT10 (required baseline)",
            "Historical_mix (required baseline)", "ALL_NO_OFFER"]
    wide = {p: g.score.to_numpy() for p, g in s[s.policy.isin(keep)].groupby("policy")}
    cust = s[s.policy == "ALL_NO_OFFER"].customer_id.to_numpy()
    bt = cluster_bootstrap(wide, cust, "Random_60pct_FREE_SHIP").sort_values("value_per_customer", ascending=False)
    bt.to_csv(OUTPUT_DIR / "july_like_backtest.csv", index=False)
    print(f"\n2b. Backtest CP04-CP07 restricted to July-like rows (n={len(cust)}):")
    print(bt.round(2).to_string(index=False))

    by_c = (e.groupby(["campaign_id", "target_segment"]).apply(fs_effect, include_groups=False)
            .free_ship_effect.unstack())
    by_c["overall"] = e.groupby("campaign_id").apply(lambda g: fs_effect(g).free_ship_effect, include_groups=False)
    by_c["july_like_share"] = e.groupby("campaign_id").july_like.mean()
    by_c.to_csv(OUTPUT_DIR / "free_ship_effect_by_campaign.csv")
    print("\n3. FREE_SHIP effect by campaign (incremental NCM per customer):")
    print(by_c.round(2).to_string())

    # 4. is the July-like gap a customer difference or a timing difference?
    e["period"] = np.where(e.campaign_id <= "CP03", "CP01-03", "CP04-07")
    tgt = e[e.target_segment == "non-member Z12"]
    cross = tgt.groupby(["period", "july_like"]).apply(fs_effect, include_groups=False).reset_index()
    cross.to_csv(OUTPUT_DIR / "july_like_by_period.csv", index=False)
    print("\n4. Non-member Z12 FREE_SHIP effect, by period x July-like:")
    print(cross.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
