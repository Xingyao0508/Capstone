"""Random 60% FREE_SHIP benchmark without the favorable-draw problem.

A. Expected stochastic policy: P(FREE_SHIP)=0.60, P(NO_OFFER)=0.40, scored directly with the DR
   pseudo-outcomes of each held-out campaign (this is the headline benchmark).
B. Monte Carlo: RANDOM_FS_SEEDS deterministic seeds, each picking floor(0.6 n) random recipients per
   campaign (same seed across campaigns); report the distribution of DR values.
Also shows how much single-draw evaluation moved the tie-breaking policies (segment / constant).
Requires outputs/backtest_pseudo_outcomes.parquet and model_comparison_by_campaign.csv (01_backtest.py).
Outputs: outputs/random_freeship_expected_value.csv, random_freeship_seed_sensitivity.csv,
         single_draw_vs_expected.csv, outputs/figures/random_freeship_seed_distribution.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uplift.config import ACTIONS, MAX_OFFER_SHARE, OUTPUT_DIR, RANDOM_FS_SEEDS, SEED
from uplift.evaluation import bootstrap_mean_ci, random_free_ship_draws

FIG = OUTPUT_DIR / "figures"


def stats(v):
    return dict(mean=v.mean(), median=np.median(v), std=v.std(ddof=1), p2_5=np.quantile(v, .025),
                p97_5=np.quantile(v, .975), min=v.min(), max=v.max())


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    q = pd.read_parquet(OUTPUT_DIR / "backtest_pseudo_outcomes.parquet")
    seeds = np.arange(RANDOM_FS_SEEDS)
    exp_rows, mc_rows, draws = [], [], {}
    for c, g in q.groupby("campaign_id"):
        Q = g[[f"q_{a}" for a in ACTIONS]].to_numpy()
        gain = Q[:, 3] - Q[:, 0]
        s = MAX_OFFER_SHARE * gain
        lo, hi = bootstrap_mean_ci(s)
        exp_rows.append(dict(heldout_campaign=c, n_customers=len(g), expected_value_vs_NO_OFFER=s.mean(), ci_low=lo, ci_high=hi))
        d = random_free_ship_draws(Q, MAX_OFFER_SHARE, seeds)
        draws[c] = d * len(g)
        mc_rows.append(dict(heldout_campaign=c, n_seeds=len(seeds), **stats(d), seed_42=d[SEED],
                            seed_42_percentile=float((d < d[SEED]).mean())))
    n_all = len(q)
    pooled = np.sum(list(draws.values()), axis=0) / n_all
    gain_all = MAX_OFFER_SHARE * (q.q_FREE_SHIP - q.q_NO_OFFER).to_numpy()
    lo, hi = bootstrap_mean_ci(gain_all)
    exp_rows.append(dict(heldout_campaign="pooled CP04-CP07", n_customers=n_all, expected_value_vs_NO_OFFER=gain_all.mean(), ci_low=lo, ci_high=hi))
    mc_rows.append(dict(heldout_campaign="pooled CP04-CP07", n_seeds=len(seeds), **stats(pooled), seed_42=pooled[SEED],
                        seed_42_percentile=float((pooled < pooled[SEED]).mean())))
    expv, mc = pd.DataFrame(exp_rows), pd.DataFrame(mc_rows)
    expv.to_csv(OUTPUT_DIR / "random_freeship_expected_value.csv", index=False)
    mc.to_csv(OUTPUT_DIR / "random_freeship_seed_sensitivity.csv", index=False)

    comp = pd.read_csv(OUTPUT_DIR / "model_comparison_by_campaign.csv")
    sd = comp[comp.single_draw_value_vs_NO_OFFER.round(9) != comp.incremental_policy_value_vs_NO_OFFER.round(9)]
    sd = sd.assign(single_draw_minus_expected=sd.single_draw_value_vs_NO_OFFER - sd.incremental_policy_value_vs_NO_OFFER)
    sd[["heldout_campaign", "model_or_policy", "single_draw_value_vs_NO_OFFER", "incremental_policy_value_vs_NO_OFFER",
        "single_draw_minus_expected"]].to_csv(OUTPUT_DIR / "single_draw_vs_expected.csv", index=False)

    fig, axes = plt.subplots(1, 5, figsize=(13, 2.8), sharey=True)
    for ax, (c, v) in zip(axes, list({k: d / (q.campaign_id == k).sum() for k, d in draws.items()}.items()) + [("pooled", pooled)]):
        ax.hist(v, bins=40, color="#c3c2b7")
        e = expv.set_index("heldout_campaign").expected_value_vs_NO_OFFER.get(c if c != "pooled" else "pooled CP04-CP07")
        ax.axvline(e, color="#2a78d6", lw=2, label="expected value")
        ax.axvline(v[SEED], color="#eb6834", lw=1.5, ls="--", label="seed 42 draw")
        ax.set_title(c, fontsize=9, loc="left"); ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("seeds"); axes[0].legend(frameon=False, fontsize=7)
    fig.supxlabel("Random 60% FREE_SHIP: incremental NCM per customer vs NO_OFFER ($)", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "random_freeship_seed_distribution.png", dpi=130); plt.close(fig)
    pd.set_option("display.width", 250)
    print(expv.round(2).to_string(index=False)); print(mc.round(2).to_string(index=False))
    print("\nSingle-draw minus expected value (tie-breaking policies):")
    print(sd.groupby("model_or_policy").single_draw_minus_expected.agg(["mean", "min", "max"]).round(2).to_string())


if __name__ == "__main__":
    main()
