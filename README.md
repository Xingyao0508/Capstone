# PromoPilot Uplift: segment-level causal policy for the EverTrail July campaign

This repo answers the capstone question, *which July customers should get which offer to
maximize incremental 14-day net contribution margin (NCM) within the constraints*. It also
responds to the Walmart sponsor's feedback:

| Sponsor feedback | Where it is addressed |
|---|---|
| Compare the current model with S-/T-learners and other causal models | `scripts/01_backtest.py`: 10 models behind one interface, plus 4 baselines |
| Explain why the learned policy underperforms random free shipping; prioritize incremental policy value over RMSE/MAE | Models are ranked only by doubly robust (DR) policy value; see *Why the earlier models lost* below |
| Evaluate across multiple held-out campaigns and assess generalizability to July | Rolling backtest on CP04–CP07, a cold-start subgroup, an out-of-time replication, and July vs. history mix |
| Make the pipeline model-agnostic | `uplift/models/base.py`: every model implements `fit(X, t, y)` and `predict_effects(X)`; allocation and evaluation call nothing else |

## Recommendation

**Send FREE_SHIP to non-members, starting with Shipping Zones 1–2. Send no discounts.**

| July action | Customers | Who |
|---|---|---|
| FREE_SHIP | 1,665 (60.0%, the cap) | All 1,284 non-members in Zones 1–2 (after holdout), plus 381 of 636 non-members in Zones 3–4 |
| NO_OFFER | 1,111 | All members, the remaining Zone 3–4 non-members, and the 139-customer measurement holdout |
| PCT_10 / PCT_20 | 0 | Their effects are negative (PCT_20) or unstable over time (PCT_10) |

All six constraints are met:
- Expected promotion spend is $150 of the $62,000 budget.
- 60.0% of customers receive an offer (cap is 60%).
- PCT_20 is 0% of offers (cap is 15%).
- 139 holdout customers (5.0%) are drawn by stratified random sampling before optimization.
- Every customer gets exactly one valid action.
- All features use information available by `policy_as_of_ts`.

**Expected incremental NCM:**
- Model projection: **≈ $10,900**.
- Historical backtest: **$6.34 per customer**, 95% CI $1.70–$10.80. Over 2,776 customers that is about $17.6K, with a range of $4.7K–$30K.

## How it compares (rolling backtest, CP04–CP07 held out one at a time)

Each policy is fit on all earlier campaigns, allocated under the official constraints, and scored on the
held-out campaign's randomized rows with a DR estimator. Values are incremental NCM per customer
versus sending nothing. Intervals come from a customer-cluster bootstrap. "Random 60% FREE_SHIP" is
scored at its exact expected value, so it is not one lucky draw.

| Policy | CP04 | CP05 | CP06 | CP07 | **Pooled** | 95% CI | Recommended minus this (95% CI) | P(recommended better) |
|---|---|---|---|---|---|---|---|---|
| **Segment FS-only (recommended)** | 3.78 | 2.53 | 11.15 | 7.76 | **6.34** | 1.70 – 10.80 | — | — |
| Constant ATE (same offer for all) | 2.41 | −1.31 | 8.64 | 11.52 | 5.36 | 0.92 – 9.79 | +0.98 (−3.14, 4.99) | 0.68 |
| Random 60% FREE_SHIP | 4.96 | −0.46 | 4.64 | 8.03 | 4.34 | 0.75 – 8.07 | +2.00 (−1.23, 4.83) | 0.90 |
| Segment, all actions allowed | 4.11 | −7.49 | 11.04 | 7.29 | 3.89 | −0.55 – 8.21 | +2.45 (−0.21, 5.29) | 0.97 |
| DR-learner | −1.20 | −3.84 | 2.57 | 11.07 | 2.16 | −2.21 – 6.43 | +4.18 (−0.13, 8.75) | 0.97 |
| Causal Forest | 2.28 | −9.14 | 4.44 | 9.94 | 2.00 | −2.49 – 6.63 | +4.34 (−0.05, 8.82) | 0.97 |
| **Team two-part XGB** (re-implemented) | 2.41 | −6.56 | 0.00 | 11.56 | 1.91 | −1.16 – 5.26 | +4.43 (−0.32, 9.18) | 0.96 |
| X-learner | −0.62 | −7.49 | 2.93 | 10.32 | 1.34 | −3.01 – 5.93 | +5.00 (0.64, 9.50) | 0.99 |
| T-learner (LightGBM) | 0.01 | −6.71 | 1.19 | 10.53 | 1.30 | −3.40 – 6.30 | +5.04 (0.51, 9.61) | 0.98 |
| S-learner | 3.33 | −3.43 | −7.41 | 9.45 | 0.49 | −3.91 – 4.83 | +5.85 (1.13, 10.67) | 0.99 |
| All NO_OFFER (required baseline) | 0 | 0 | 0 | 0 | 0.00 | — | +6.34 (1.70, 10.80) | 1.00 |
| **Team T-learner XGB** (re-implemented) | −2.74 | −4.28 | 2.56 | 4.38 | −0.00 | −4.17 – 3.94 | +6.34 (2.29, 10.73) | 1.00 |
| Historical mix (required baseline) | 3.03 | −5.17 | −3.67 | 4.79 | −0.20 | −3.02 – 2.46 | +6.54 (2.68, 10.52) | 1.00 |
| Propensity PCT_10 (required baseline) | 3.16 | −10.75 | −6.44 | 5.04 | −2.14 | −6.58 – 2.06 | +8.48 (3.13, 13.93) | 1.00 |

How to read this:
- The recommended policy has the highest pooled value. It is the only personalized policy whose
  95% CI excludes zero and which is positive in all four held-out campaigns.
- It beats the team's T-learner and the three required baselines with 95% confidence. It beats the
  team's two-part model with 96% probability (the CI just touches zero) and random FREE_SHIP with
  90% probability.
- Cold-start check: on test rows with no prior campaign email (the situation of every July customer),
  the recommended policy is again best at $7.30/customer (`outputs/backtest_cold_start.csv`).
- Robustness: every variant of the segment model scores $6.0–$6.8 pooled, above random FREE_SHIP
  ($4.34). The variants are shrinkage k = 0, 100, 200 or 500; four zones instead of two; member only;
  zone only (`outputs/segment_sensitivity.csv`).

## July policy under four independent "referees"

July outcomes do not exist, so each July policy's dollar value has to come from some model. To avoid
grading each policy only with its own model, every policy is valued under four referees: raw
randomized cell effects (R1, R2) and each earlier team model's own July predictions (R3, R4).
Units are total expected incremental NCM for 2,776 customers (`outputs/july_policy_comparison.csv`).

| July policy | Offers | Spend | R1 segment cells | R2 member×zone×tier | R3 team T-learner model | R4 team two-part model | Average |
|---|---|---|---|---|---|---|---|
| **This repo** | 1,665 FS | $150 | 11,928 | 11,969 | 3,816 | 1,331 | **7,261** |
| Team T-learner submission | 1,459 FS + 206 P10 | $1,111 | 5,892 | 6,288 | 6,407 | 986 | 4,893 |
| Team two-part submission | 1,665 FS | $167 | 5,662 | 9,270 | 3,676 | 1,746 | 5,089 |
| Random 60% FREE_SHIP | 1,665 FS | $166 | 6,185 | 7,694 | 3,636 | 1,382 | 4,724 |
| Propensity PCT_10 (required) | 1,665 P10 | $7,802 | −1,416 | −1,165 | −8,815 | −2,362 | −3,440 |
| Historical mix (required) | 996/218/451 | $6,627 | −573 | 1,110 | −3,270 | −2,059 | −1,198 |

Each earlier model ranks its own policy first, as any optimizer does under its own predictions. That
is exactly why the held-out backtest above, not these projections, is the evidence used to choose a
model.

## Why the earlier models lost to random free shipping

1. **Weak, concentrated signal.** The only effect that is both large and stable is *FREE_SHIP
   for non-members in Zones 1–2*: +$8.88 per customer (t = 2.8). It was +$5.9 in CP01–05 and
   replicated at +$15.9 (t = 2.3) in CP06–07 (`outputs/segment_replication.csv`). Spread over 43
   mostly-zero features, a shallow tree model cannot isolate it.
2. **Models were tuned for RMSE, not for decisions.** RMSE rewards predicting who places a $1,000
   order. That says nothing about who responds to an offer. The tuned two-part model often predicted
   no positive effect at all, so it offered almost no one in CP04–CP06 (it offered 34% on average,
   against a 60% cap).
3. **A single test campaign is too noisy.** One campaign has about 1,060 randomized rows. In this
   data, the same policy evaluated on a different random 60% of a campaign moved by about $7 per
   customer, larger than most gaps between models. CP07 happened to favor the earlier models: all
   of them score $10–12 there and much less elsewhere.
4. **Discounts do not pay.** PCT_20 loses money in every segment, and its segment pattern replicates
   (early/late correlation 0.84). PCT_10's segment effects do not replicate (correlation −0.06),
   so a model that learns them is fitting noise. That is why the recommended model is FREE_SHIP-only.

## Method

- **Data.** The inputs are the team pipeline's master tables (`data/`, from Xingyao0508/Capstone Steps 01–03
  and 07). Those steps carry the 79 data-quality tests and the leakage/perturbation tests. Features use
  events strictly before `send_ts` (history) or at/before `policy_as_of_ts` (July).
- **Estimation data.** Only the 7,527 randomized `exploration` rows are used. The `business_rule` rows
  withheld offers from the most active customers, so naive comparisons on them are biased.
- **Segment uplift model.** Each `is_member × zone_group` cell gets a randomized difference in mean
  NCM per action. It is shrunk toward the pooled effect with weight n/(n+200) (`uplift/models/segment.py`).
  This is a CATE estimator with a coarse, pre-specified covariate set.
- **Promotion cost.** Mean realized `promo_cost_14d` per action × cell. Cost is incurred only on
  redemption, so the redemption rate is built in.
- **Allocation.** SciPy/HiGHS MILP maximizing predicted incremental NCM, subject to the budget, the
  60% offer cap, the PCT_20 ≤ 15% of offers rule, and the holdout. Exact ties within a segment are
  broken at random, which keeps the Zone 3–4 non-member slots usable as a randomized test.
- **Holdout.** 139 customers are drawn by stratified random sampling within the four segments
  *before* optimization. To measure July, compare the full policy arm against the holdout.
- **Evaluation.** Rolling CP04–CP07. The DR estimator uses known within-campaign assignment shares,
  and its nuisance outcome model is fit only on earlier campaigns. A customer-cluster bootstrap gives
  the intervals.

## Limitations

- **Segment choice.** The `is_member × zone_group` split was chosen after looking at all exploration
  data. Mitigations: the effect was found in CP01–05 and replicated in CP06–07; the result is
  insensitive to the exact split; and the backtest re-estimates the effects in each fold from
  training campaigns only.
- **Margin over random FREE_SHIP.** The advantage is +$2.00 per customer and its 95% CI includes zero.
  The main gains are over discounting policies and the earlier models.
- **Return timing.** NCM counts only refunds inside the 14-day window (team definition). FREE_SHIP's
  average effect falls from +$3.56 to +$2.87 when all refunds are counted.
- **Why Zones 1–2?** The reason Zones 1–2 respond more is not yet explained. Check shipping revenue
  and basket size by zone before presenting a causal story.
- **Projections.** July dollar figures are projections. The holdout is what measures the realized
  uplift.

## Run

```bash
pip install -r requirements.txt
python run_all.py        # backtest -> diagnostics -> July policy -> tests  (~1 minute)
```

To add a model, implement `fit` / `predict_effects` (`uplift/models/base.py`) and register it in
`uplift/models/__init__.py`. Every script picks it up.

```text
uplift/      config, data loading, models/, allocation (cost, holdout, MILP), evaluation (DR), baselines
scripts/     01_backtest.py, 02_segment_diagnostics.py, 03_july_policy.py
tests/       interface, leakage guards, planted-effect recovery, constraint and submission checks
data/        team pipeline master tables and the two earlier July submissions (for comparison)
outputs/     every table quoted above
policy_submission.csv
```
