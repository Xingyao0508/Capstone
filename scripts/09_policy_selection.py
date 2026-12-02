"""Model / policy selection by incremental policy value (uplift.selection), not prediction error.

Builds the comparison table (POLICY METRICS first, PREDICTION DIAGNOSTICS second), applies the
selection rule, and decides between Outcome A (personalized policy) and Outcome B (simpler policy).
Requires 01_backtest.py outputs.
Outputs: outputs/model_comparison_summary.csv, policy_value_comparison.csv, final_policy_selection.csv,
         final_policy_decision.csv, figures/policy_value_by_campaign.png, figures/policy_value_pooled_ci.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uplift.config import BACKTEST_CAMPAIGNS, OUTPUT_DIR
from uplift.evaluation import cluster_bootstrap
from uplift.models import REGISTRY, build
from uplift.selection import personalization_supported, select_policy

REFERENCE = "Random_60pct_FREE_SHIP"
FIG = OUTPUT_DIR / "figures"
BASELINE_COMPLEXITY = {"ALL_NO_OFFER": "none", REFERENCE: "constant", "Historical_mix (required baseline)": "constant",
                       "Propensity_PCT10 (required baseline)": "ml"}


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    comp = pd.read_csv(OUTPUT_DIR / "model_comparison_by_campaign.csv")
    diag = pd.read_csv(OUTPUT_DIR / "model_prediction_diagnostics.csv").groupby("policy")[
        ["rmse", "mae", "r2", "purchase_average_precision", "purchase_recall_at_k"]].mean()
    scores = pd.read_parquet(OUTPUT_DIR / "backtest_scores.parquet").sort_values(["campaign_id", "customer_id"])
    wide = {p: g.score.to_numpy() for p, g in scores.groupby("policy")}
    cust = scores[scores.policy == REFERENCE].customer_id.to_numpy()
    vs_ref = cluster_bootstrap(wide, cust, REFERENCE).set_index("policy")
    complexity = {**BASELINE_COMPLEXITY, **{n: REGISTRY[n](["x"], ["y"]).complexity for n in REGISTRY}}
    by_c = comp.pivot(index="model_or_policy", columns="heldout_campaign", values="incremental_policy_value_vs_NO_OFFER")
    n_c = comp.pivot(index="model_or_policy", columns="heldout_campaign", values="n_customers")
    hajek = comp.assign(w=comp.hajek_incremental_vs_NO_OFFER * comp.n_customers).groupby("model_or_policy").w.sum() / n_c.sum(axis=1)
    summ = pd.DataFrame({"policy": by_c.index, "complexity": by_c.index.map(complexity),
                         "pooled_value": vs_ref.loc[by_c.index, "value_per_customer"].to_numpy(),
                         "ci_low": vs_ref.loc[by_c.index, "ci_low"].to_numpy(), "ci_high": vs_ref.loc[by_c.index, "ci_high"].to_numpy(),
                         "mean_campaign_value": by_c.mean(axis=1).to_numpy(), "median_campaign_value": by_c.median(axis=1).to_numpy(),
                         **{f"{c}_value": by_c[c].to_numpy() for c in BACKTEST_CAMPAIGNS},
                         "n_positive_campaigns": (by_c > 0).sum(axis=1).to_numpy(),
                         "vs_random_FS": vs_ref.loc[by_c.index, "diff_vs_reference"].to_numpy(),
                         "vs_random_FS_ci_low": vs_ref.loc[by_c.index, "diff_ci_low"].to_numpy(),
                         "vs_random_FS_ci_high": vs_ref.loc[by_c.index, "diff_ci_high"].to_numpy(),
                         "prob_beats_random_FS": vs_ref.loc[by_c.index, "prob_beats_reference"].to_numpy(),
                         "hajek_pooled_value_sensitivity": hajek.loc[by_c.index].to_numpy()}).reset_index(drop=True)
    best = summ[(summ.ci_low > 0)].sort_values("pooled_value", ascending=False).policy.iloc[0] if (summ.ci_low > 0).any() else REFERENCE
    vs_best = cluster_bootstrap(wide, cust, best).set_index("policy")
    paired = {p: (vs_best.loc[p, "diff_vs_reference"], vs_best.loc[p, "diff_ci_low"], vs_best.loc[p, "diff_ci_high"]) for p in vs_best.index}
    selected, sel = select_policy(summ, paired)
    sel["diff_vs_best"] = sel.policy.map(lambda p: paired[p][0])
    sel["diff_vs_best_ci"] = sel.policy.map(lambda p: f"{paired[p][1]:+.2f} to {paired[p][2]:+.2f}")
    supported = personalization_supported(sel, selected)

    pol_cols = ["policy", "complexity", "pooled_value", "ci_low", "ci_high", "mean_campaign_value", "median_campaign_value"] + \
               [f"{c}_value" for c in BACKTEST_CAMPAIGNS] + ["n_positive_campaigns", "vs_random_FS", "vs_random_FS_ci_low",
                                                              "vs_random_FS_ci_high", "prob_beats_random_FS", "hajek_pooled_value_sensitivity"]
    table = sel[pol_cols].set_index("policy").add_prefix("POLICY__").join(diag.add_prefix("PREDICTION_DIAG__"))
    table = table.sort_values("POLICY__pooled_value", ascending=False)
    table.to_csv(OUTPUT_DIR / "model_comparison_summary.csv")
    sel[pol_cols].sort_values("pooled_value", ascending=False).to_csv(OUTPUT_DIR / "policy_value_comparison.csv", index=False)
    out = pd.DataFrame({"model_or_policy": sel.policy, "mean_incremental_policy_value": sel.mean_campaign_value,
                        "median_incremental_policy_value": sel.median_campaign_value,
                        **{f"{c}_value": sel[f"{c}_value"] for c in BACKTEST_CAMPAIGNS},
                        "pooled_incremental_policy_value": sel.pooled_value, "number_of_positive_campaigns": sel.n_positive_campaigns,
                        "confidence_interval": sel.apply(lambda r: f"{r.ci_low:+.2f} to {r.ci_high:+.2f}", axis=1),
                        "vs_random_FREE_SHIP": sel.vs_random_FS, "vs_random_FREE_SHIP_ci": sel.apply(lambda r: f"{r.vs_random_FS_ci_low:+.2f} to {r.vs_random_FS_ci_high:+.2f}", axis=1),
                        "diff_vs_best": sel.diff_vs_best, "diff_vs_best_ci": sel.diff_vs_best_ci,
                        "RMSE": sel.policy.map(diag.rmse), "MAE": sel.policy.map(diag.mae),
                        "purchase_average_precision": sel.policy.map(diag.purchase_average_precision),
                        "purchase_recall": sel.policy.map(diag.purchase_recall_at_k),
                        "complexity_level": sel.complexity, "selected_or_not": sel.selected_or_not, "reason": sel.reason})
    out.sort_values("pooled_incremental_policy_value", ascending=False).to_csv(OUTPUT_DIR / "final_policy_selection.csv", index=False)
    personalized = sel[sel.complexity.isin(["segment", "ml"]) & (sel.policy != "Propensity_PCT10 (required baseline)")]
    best_pers = personalized.sort_values("pooled_value", ascending=False).iloc[0]
    decision = pd.DataFrame([dict(
        selected_policy=selected, best_policy_point_estimate=best, outcome="A: personalized policy" if supported else "B: simpler policy",
        best_personalized_policy=best_pers.policy, best_personalized_vs_random_FS=best_pers.vs_random_FS,
        best_personalized_vs_random_FS_ci=f"{best_pers.vs_random_FS_ci_low:+.2f} to {best_pers.vs_random_FS_ci_high:+.2f}",
        statement=("A personalized policy reliably outperforms the expected random FREE_SHIP benchmark." if supported else
                   "Current randomized evidence does not demonstrate a reliable incremental benefit from complex customer-level "
                   "personalization beyond a simpler FREE_SHIP-focused policy."))])
    decision.to_csv(OUTPUT_DIR / "final_policy_decision.csv", index=False)

    order = sel.sort_values("pooled_value", ascending=False).policy.tolist()
    color = lambda p: "#2a78d6" if p == selected else ("#eb6834" if p == best_pers.policy else "#898781")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for p in order:
        ax.plot(BACKTEST_CAMPAIGNS, by_c.loc[p, BACKTEST_CAMPAIGNS], marker="o", lw=2.2 if p in (selected, best_pers.policy) else 0.8,
                color=color(p), alpha=1 if p in (selected, best_pers.policy) else 0.5, label=p if p in (selected, best_pers.policy) else None)
    ax.axhline(0, color="#0b0b0b", lw=0.8); ax.set_ylabel("Incremental NCM per customer vs NO_OFFER ($)")
    ax.set_title("Held-out policy value by campaign (grey: all other models and baselines)", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "policy_value_by_campaign.png", dpi=130); plt.close(fig)
    s = sel.set_index("policy").loc[order[::-1]]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(s.pooled_value, range(len(s)), xerr=[s.pooled_value - s.ci_low, s.ci_high - s.pooled_value], fmt="o",
                color="#0b0b0b", ecolor="#898781", capsize=3)
    for i, p in enumerate(s.index):
        if p in (selected, best_pers.policy):
            ax.plot(s.loc[p, "pooled_value"], i, "o", color=color(p), ms=9)
    ax.axvline(0, color="#0b0b0b", lw=0.8); ax.axvline(s.loc[REFERENCE, "pooled_value"], color="#2a78d6", ls="--", lw=1)
    ax.set_yticks(range(len(s)), s.index, fontsize=8); ax.set_xlabel("Pooled incremental NCM per customer, CP04-CP07, 95% CI ($)")
    ax.set_title("Average held-out policy value (blue: selected; orange: best personalized; dashed: expected random 60% FREE_SHIP)", loc="left", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); fig.savefig(FIG / "policy_value_pooled_ci.png", dpi=130); plt.close(fig)
    pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 110)
    print(out.sort_values("pooled_incremental_policy_value", ascending=False).round(2).to_string(index=False))
    print("\n", decision.T.to_string())


if __name__ == "__main__":
    main()
