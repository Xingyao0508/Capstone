"""Does what works on historical customers carry over to the July population?

1. Adversarial validation: how separable are historical exploration rows from July
   customers, and which features cause the shift?
2. July-like history: rows with no prior campaign email AND no recorded order in the last
   90 days (true of every July customer by data design, not a sign of inactivity). Re-check the segment effects and the
   backtest policy values on those rows only.
3. Stability over time: the FREE_SHIP effect by campaign, overall and in the
   target segment.
5. Generalization audit (pre-decision fields only): numeric SMDs, categorical share differences, and
   missingness, with every field labelled observed vs structurally unavailable. July customers were
   intentionally excluded from historical campaigns, and the order data after the organic pre-period
   (ends 2025-01-09) only records campaign-attributed orders, so their missing email/offer history and
   zero recent-purchase counts are a data-availability / design difference, NOT evidence of inactivity.
Outputs: outputs/july_adversarial_validation.csv, july_like_segment_effects.csv,
         july_like_backtest.csv, free_ship_effect_by_campaign.csv, july_generalization_audit.csv,
         july_missingness_shift.csv, july_shift_conclusion.csv, figures/july_feature_shift.png
Requires outputs/backtest_scores.parquet (run 01_backtest.py first).
"""
import sys
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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


EMAIL_OFFER = ["prior_emails_delivered", "prior_email_opens", "prior_email_clicks", "historical_open_rate", "historical_click_rate",
               "days_since_last_email_open", "days_since_last_email_click", "prior_offer_redemption_rate"]
PREPERIOD_ONLY = ["prior_order_count", "days_since_last_order", "historical_return_rate"]


def field_status(c):
    if c in EMAIL_OFFER:
        return "structurally unavailable: July customers were excluded from historical campaigns"
    if c in STRUCTURAL:
        return "not observable by design: recent orders of non-campaign customers are not recorded after 2025-01-09"
    if c in PREPERIOD_ONLY:
        return "observed only for the organic pre-period (to 2025-01-09)"
    return "observed"


def shift_level(x, low, high):
    return "low" if x < low else ("moderate" if x < high else "high")


def generalization_audit(e, j, num, cat):
    rows = []
    for c in num:
        h, jj = e[c].astype(float), j[c].astype(float)
        sd = np.sqrt((h.var() + jj.var()) / 2)
        rows.append(dict(field=c, kind="numeric", status=field_status(c), hist_mean=h.mean(), july_mean=jj.mean(), hist_median=h.median(),
                         july_median=jj.median(), standardized_mean_difference=(jj.mean() - h.mean()) / sd if sd > 0 else np.nan,
                         level="", hist_share=np.nan, july_share=np.nan, abs_share_difference=np.nan))
    for c in cat + ["is_member"]:
        hs = e[c].astype(object).fillna("Missing").astype(str).value_counts(normalize=True)
        js = j[c].astype(object).fillna("Missing").astype(str).value_counts(normalize=True)
        for lvl in sorted(set(hs.index) | set(js.index)):
            rows.append(dict(field=c, kind="categorical", status=field_status(c), level=lvl, hist_share=hs.get(lvl, 0.0),
                             july_share=js.get(lvl, 0.0), abs_share_difference=abs(js.get(lvl, 0.0) - hs.get(lvl, 0.0))))
    audit = pd.DataFrame(rows)
    miss = pd.DataFrame({"field": num + cat, "status": [field_status(c) for c in num + cat],
                         "historical_missing_rate": [e[c].isna().mean() for c in num + cat],
                         "july_missing_rate": [j[c].isna().mean() for c in num + cat],
                         "july_true_observed_zero_rate": [np.nan if field_status(c) != "observed" or c in cat else float((j[c] == 0).mean()) for c in num + cat],
                         "july_structural_zero_or_missing_rate": [float((j[c].isna() | (j[c] == 0)).mean()) if field_status(c) != "observed" and c in num else np.nan
                                                                  for c in num + cat]})
    miss["difference"] = miss.july_missing_rate - miss.historical_missing_rate
    num_a = audit[audit.kind == "numeric"].assign(abs_smd=lambda d: d.standardized_mean_difference.abs())
    cat_a = audit[audit.kind == "categorical"]
    obs_n, obs_c = num_a[num_a.status == "observed"], cat_a[cat_a.status == "observed"]
    hist_n, hist_c = num_a[num_a.status != "observed"], cat_a[cat_a.status != "observed"]
    groups = [("observed categorical profile (member, tier, zone, region, channel, category)", None, obs_c),
              ("observed numeric (tenure, web activity)", obs_n, None),
              ("history fields unavailable / unobservable by design", hist_n, hist_c)]
    concl = []
    for grp, dn, dc in groups:
        mx_smd = dn.abs_smd.max() if dn is not None else np.nan
        mx_cat = dc.abs_share_difference.max() if dc is not None and len(dc) else np.nan
        levels = ([shift_level(mx_smd, .1, .25)] if dn is not None else []) + ([shift_level(mx_cat, .05, .10)] if dc is not None and len(dc) else [])
        concl.append(dict(field_group=grp, max_abs_smd=mx_smd,
                          largest_smd_fields=", ".join(dn.sort_values("abs_smd", ascending=False).field.head(3)) if dn is not None else "",
                          max_abs_category_share_difference=mx_cat, shift_level=max(levels, key=["low", "moderate", "high"].index)))
    concl = pd.DataFrame(concl)
    concl.loc[len(concl)] = dict(field_group="OVERALL", max_abs_smd=np.nan, largest_smd_fields="", max_abs_category_share_difference=np.nan,
                                 shift_level=f"MODERATE overall: {concl.shift_level[0]} on categorical profile, {concl.shift_level[1]} on tenure/web "
                                             f"(tenure partly mechanical: the June 20 cutoff is later than every historical send), "
                                             f"{concl.shift_level[2]} on history fields by design (not inactivity)")
    return audit, miss, concl, num_a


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

    audit, miss, concl, num_a = generalization_audit(e, j, num, cat)
    audit.to_csv(OUTPUT_DIR / "july_generalization_audit.csv", index=False)
    miss.to_csv(OUTPUT_DIR / "july_missingness_shift.csv", index=False)
    concl.to_csv(OUTPUT_DIR / "july_shift_conclusion.csv", index=False)
    print("\n5. July generalization audit:"); print(concl.round(3).to_string(index=False))
    print(miss[miss.difference.abs() > 0.05].round(3).to_string(index=False))
    fig_dir = OUTPUT_DIR / "figures"; fig_dir.mkdir(exist_ok=True)
    s = num_a.dropna(subset=["abs_smd"]).sort_values("abs_smd").tail(18)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(s.field, s.standardized_mean_difference, color=np.where(s.status == "observed", "#2a78d6", "#c3c2b7"))
    for x in (-0.1, 0.1):
        ax.axvline(x, color="#898781", ls="--", lw=0.8)
    ax.set_xlabel("Standardized mean difference, July minus historical exploration")
    ax.set_title("Historical vs July feature shift (blue: observed; grey: unavailable / unobservable by design)", loc="left", fontsize=9)
    ax.tick_params(axis="y", labelsize=7); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(fig_dir / "july_feature_shift.png", dpi=130); plt.close(fig)

    # 4. is the July-like gap a customer difference or a timing difference?
    e["period"] = np.where(e.campaign_id <= "CP03", "CP01-03", "CP04-07")
    tgt = e[e.target_segment == "non-member Z12"]
    cross = tgt.groupby(["period", "july_like"]).apply(fs_effect, include_groups=False).reset_index()
    cross.to_csv(OUTPUT_DIR / "july_like_by_period.csv", index=False)
    print("\n4. Non-member Z12 FREE_SHIP effect, by period x July-like:")
    print(cross.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
