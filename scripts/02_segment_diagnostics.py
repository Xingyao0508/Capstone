"""Evidence that the segment pattern is real and stable, not a lucky split.

1. Out-of-time replication: cell effects estimated on CP01-05 vs CP06-07.
2. Sensitivity of the backtest to the shrinkage pseudo-count k and to zone granularity.
3. July population vs historical exploration rows on the segment variables.
Outputs: outputs/segment_replication.csv, segment_sensitivity.csv, july_vs_history_mix.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uplift.allocation import SegmentCost, allocate
from uplift.config import ACTIONS, BACKTEST_CAMPAIGNS, OUTPUT_DIR
from uplift.data import feature_lists, load_exploration, load_july
from uplift.evaluation import dr_scores, nuisance_outcomes, one_hot
from uplift.models.segment import SegmentUplift


def cell_effects(df):
    out = []
    for (m, z), g in df.groupby(["is_member", "zone_group"]):
        y0 = g[g.t == 0].ncm_14d
        for a in (1, 2, 3):
            ya = g[g.t == a].ncm_14d
            se = np.sqrt(ya.var() / len(ya) + y0.var() / len(y0))
            out.append(dict(is_member=m, zone_group=z, action=ACTIONS[a],
                            effect=ya.mean() - y0.mean(), t_stat=(ya.mean() - y0.mean()) / se, n=len(g)))
    return pd.DataFrame(out)


def main():
    num, cat = feature_lists()
    e = load_exploration()
    early, late = cell_effects(e[e.campaign_id <= "CP05"]), cell_effects(e[e.campaign_id >= "CP06"])
    rep = early.merge(late, on=["is_member", "zone_group", "action"], suffixes=("_CP01_05", "_CP06_07"))
    rep["same_sign"] = np.sign(rep.effect_CP01_05) == np.sign(rep.effect_CP06_07)
    rep.to_csv(OUTPUT_DIR / "segment_replication.csv", index=False)
    pd.set_option("display.width", 250)
    print(rep.round(2).to_string(index=False))
    for a in ACTIONS[1:]:
        r = rep[rep.action == a]
        print(f"{a}: correlation of cell effects early vs late = {np.corrcoef(r.effect_CP01_05, r.effect_CP06_07)[0, 1]:+.2f}")

    # sensitivity
    variants = {f"FS_only k={k}": dict(k=k, segments=["is_member", "zone_group"]) for k in (0, 100, 200, 500)}
    variants["FS_only k=200, 4 zones"] = dict(k=200, segments=["is_member", "shipping_zone"])
    variants["FS_only k=200, member only"] = dict(k=200, segments=["is_member"])
    variants["FS_only k=200, zone only"] = dict(k=200, segments=["zone_group"])
    rows = []
    for c in BACKTEST_CAMPAIGNS:
        tr, te = e[e.campaign_id < c].reset_index(drop=True), e[e.campaign_id == c].reset_index(drop=True)
        mu = nuisance_outcomes(tr, te, num, cat)
        costs = SegmentCost().fit(tr, tr.t.to_numpy(), tr.promo_cost_14d.to_numpy()).predict(te)
        for name, kw in variants.items():
            m = SegmentUplift(allowed_actions=(3,), **kw).fit(tr, tr.t.to_numpy(), tr.ncm_14d.to_numpy())
            acts = allocate(m.predict_effects(te), costs, n_reference=2776)
            rows.append(dict(variant=name, campaign_id=c,
                             value=dr_scores(one_hot(acts), te.ncm_14d.to_numpy(), te.t.to_numpy(), mu).mean()))
    sens = pd.DataFrame(rows).pivot(index="variant", columns="campaign_id", values="value")
    sens["pooled_mean"] = sens.mean(axis=1)
    sens.to_csv(OUTPUT_DIR / "segment_sensitivity.csv")
    print(sens.round(2).to_string())

    j = load_july()
    mix = pd.DataFrame({
        "july_share": j.groupby(["is_member", "zone_group"]).size() / len(j),
        "history_exploration_share": e.groupby(["is_member", "zone_group"]).size() / len(e)})
    mix.to_csv(OUTPUT_DIR / "july_vs_history_mix.csv")
    print(mix.round(3))


if __name__ == "__main__":
    main()
