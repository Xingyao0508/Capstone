"""Transparent policy-selection rule (Walmart feedback: policy value first, simplicity on ties).

Priority: 1 incremental policy value, 2 stability across held-out campaigns, 3 uncertainty,
4 simplicity, 5 supporting predictive metrics (reported, never used to choose).

  reliable   = pooled DR value vs NO_OFFER has 95% CI lower bound > 0
               and the value is positive in at least MIN_POSITIVE_CAMPAIGNS of the held-out campaigns
  best       = reliable policy with the highest pooled value
  selected   = the simplest reliable policy whose paired difference from `best` is not significantly
               negative (CI of selected - best includes 0); ties in complexity -> higher pooled value
  personalization is supported only if a segment/ML policy is selected AND it beats the expected
  random-FREE_SHIP benchmark with a paired CI lower bound > 0.
"""
import pandas as pd

COMPLEXITY_LEVEL = {"none": 0, "constant": 1, "segment": 2, "ml": 3}
MIN_POSITIVE_CAMPAIGNS = 3


def select_policy(summary, paired_vs_best, min_positive=MIN_POSITIVE_CAMPAIGNS):
    """summary: one row per policy with columns policy, complexity, pooled_value, ci_low,
    n_positive_campaigns, vs_random_FS_ci_low. paired_vs_best: policy -> (diff, ci_low, ci_high) of
    policy minus best. Returns (selected policy name, DataFrame with selected_or_not + reason)."""
    s = summary.copy()
    s["level"] = s.complexity.map(COMPLEXITY_LEVEL)
    s["reliable"] = (s.ci_low > 0) & (s.n_positive_campaigns >= min_positive)
    if not s.reliable.any():
        sel = "ALL_NO_OFFER"
        s["selected_or_not"] = s.policy == sel
        s["reason"] = "no policy reliably beats NO_OFFER"
        return sel, s
    best = s[s.reliable].sort_values("pooled_value", ascending=False).policy.iloc[0]
    s["not_worse_than_best"] = s.policy.map(lambda p: p == best or paired_vs_best[p][2] >= 0 if p in paired_vs_best else p == best)
    pool = s[s.reliable & s.not_worse_than_best].sort_values(["level", "pooled_value"], ascending=[True, False])
    sel = pool.policy.iloc[0]
    s["selected_or_not"] = s.policy == sel

    def reason(r):
        if r.policy == sel:
            why = "simplest policy statistically indistinguishable from the best" if sel != best else "highest reliable policy value"
            return f"SELECTED: {why}"
        if not r.reliable:
            return "not reliable: CI vs NO_OFFER includes 0 or too few positive campaigns"
        if not r.not_worse_than_best:
            return "reliable but significantly below the best policy"
        return "reliable and not significantly different, but a simpler policy is available"

    s["reason"] = s.apply(reason, axis=1)
    return sel, s


def personalization_supported(selection, selected):
    r = selection.set_index("policy").loc[selected]
    return bool(r.level >= COMPLEXITY_LEVEL["segment"] and r.vs_random_FS_ci_low > 0)
