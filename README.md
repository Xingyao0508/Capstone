# PromoPilot Uplift: segment-level causal policy for the EverTrail July campaign

This repo answers the capstone question, *which July customers should get which offer to
maximize incremental 14-day net contribution margin (NCM) within the constraints*. It also
responds to the Walmart sponsor's feedback:

| Sponsor feedback | Where it is addressed |
|---|---|
| Compare the current model with S-/T-learners and other causal models | `scripts/01_backtest.py`: 10 models behind one interface, plus 4 baselines |
| Explain why the learned policy underperforms random free shipping; prioritize incremental policy value over RMSE/MAE | Models are ranked only by doubly robust (DR) policy value; see *Why the earlier models lost* below |
| Evaluate across multiple held-out campaigns and assess generalizability to July | Rolling backtest on CP04–CP07; a clean train/validation/test selection with CP07 untouched (`scripts/05_clean_selection.py`); July generalizability checks (`scripts/04_july_generalizability.py`) |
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

**Expected incremental NCM:** model projection **≈ $10,900** for July, with expected promotion spend of about $150.

**What the evidence supports (see *Clean evaluation* below):**
- **Established:** sending FREE_SHIP and no discounts beats sending nothing and beats every discounting policy.
- **Best estimate, not yet proven:** targeting non-members in Zones 1–2 beats choosing the 60% at random.
  The July holdout and a targeting test in July should settle it.

## Clean evaluation (train / validation / test, CP07 untouched)

`scripts/05_clean_selection.py` treats the segment design itself as something to tune. There are 110
candidates: no segmentation; every single variable and every pair from 10 pre-decision variables; each
with FREE_SHIP-only or all actions allowed. Selection uses only campaigns before CP07:

- **Standard:** train on CP01–05 and select on CP06.
- **Middle:** forward validation on CP04, CP05 and CP06 (each trained on the campaigns before it); select on the average.

Both procedures pick **`is_member × zone_group`, FREE_SHIP-only** as candidate #1 of 110. Four of the
top five candidates contain `is_member`, and all of the top five are FREE_SHIP-only
(`outputs/clean_selection_validation.csv`). The selected design is then refit on CP01–06 and scored
once on CP07:

| CP07 test (scored once) | Incremental NCM / customer | 95% CI | vs random 60% FREE_SHIP |
|---|---|---|---|
| Selected design (member × zone, FREE_SHIP-only) | **$7.76** | 0.99 – 15.41 | −$0.27 (−6.47, +5.22); P(better) = 0.48 |
| Random 60% FREE_SHIP | $8.03 | 1.88 – 15.00 | — |

So the selected policy clearly beats sending nothing. Against random FREE_SHIP, one campaign
(about 1,060 randomized rows, CI half-width about ±$6) cannot resolve an expected gap of $0–2 per
customer. Resolving it would take roughly 9× the randomized data.

## Model comparison (rolling backtest, CP04–CP07 held out one at a time)

**Caveat for the first row:** the segment model's design (variables, FREE_SHIP-only) was first chosen
after viewing all exploration data, so its backtest numbers below are optimistic. Treat the
*Clean evaluation* above as its honest score. The other rows use fixed settings and are unaffected.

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
- None of the ten causal-ML models, including both earlier team models, beats random 60% FREE_SHIP.
  The earlier team models differ from each other by +$1.92 per customer (two-part minus T-learner,
  95% CI −$2.35 to +$6.30): not significant.
- All three required baselines lose to random FREE_SHIP, and the two discounting baselines lose money.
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

## Generalizability to July customers

`scripts/04_july_generalizability.py`. Every July customer has no campaign history (no prior email or
offer) and no order in the last 90 days.

1. **The population shift is large, but not on the variables the policy uses.** An adversarial
   classifier separates history from July with AUC 0.89 on all 43 features. That is mostly
   structural: July customers have no email history and no recent orders. Without those features the
   AUC is still 0.73, driven by days since last order, tenure and days since last session. On
   `is_member` and `zone_group` alone the AUC is **0.50**, so the two populations look identical on
   the policy's inputs (`outputs/july_adversarial_validation.csv`).
2. **On July-like historical rows** (no prior email and no 90-day order; 760 test rows in CP04–07), the
   recommended policy is again the best: $7.37 per customer against $4.77 for random FREE_SHIP
   (P(better) = 0.80, not significant). The team two-part (−$1.10) and T-learner (−$4.04) are
   negative there (`outputs/july_like_backtest.csv`).
3. **Caution, because the target-segment effect is weaker on July-like rows overall.** Pooled, the
   non-member Z12 FREE_SHIP effect is +$1.9 on July-like rows versus +$13.1 on other rows. Most of the
   gap comes from timing: July-like rows are concentrated in CP01–03, when FREE_SHIP did not pay for
   anyone. Within CP04–07 the effect is similar: +$9.5 (July-like) versus +$11.2 (other)
   (`outputs/july_like_by_period.csv`).
4. **FREE_SHIP's effect grew over time.** Its overall effect per customer was −$3.6 in CP01, −$3.3 in
   CP02, +$2.2 in CP03, +$8.7 in CP04, +$0.2 in CP05, +$7.6 in CP06 and +$12.6 in CP07
   (`outputs/free_ship_effect_by_campaign.csv`). This favors FREE_SHIP for a July send, but the
   reason (season, campaign theme, drift) is unknown. July is two months beyond the data, and
   `policy_as_of_ts` precedes the send by one week.

## Why the earlier models lost to random free shipping

1. **Weak, concentrated signal.** The only effect that is both large and stable is *FREE_SHIP
   for non-members in Zones 1–2*: +$8.88 per customer (t = 2.8). It was +$5.9 in CP01–05 and
   replicated at +$15.9 (t = 2.3) in CP06–07 (`outputs/segment_replication.csv`). Spread over 43
   mostly-zero features, a shallow tree model cannot isolate it.
2. **Models were tuned for RMSE, not for decisions.** RMSE rewards predicting who places a $1,000
   order. That says nothing about who responds to an offer. The tuned two-part model often predicted
   no positive effect at all: across the backtest it offered 34% of customers on average (cap 60%),
   and in CP06 it offered no one.
3. **A single test campaign is too noisy.** One campaign has about 1,060 randomized rows. In this
   data, the same policy evaluated on a different random 60% of a campaign moved by about $7 per
   customer, larger than most gaps between models. CP07 alone favors the ML models: they score
   $9.5–$11.6 there, but far less in the other three campaigns. Judged on CP07 alone, the wrong model
   would have been chosen.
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

- **Segment choice.** The split was first noticed on all exploration data. A clean selection that
  never touches CP07 picks the same design (#1 of 110), but on CP07 it ties random FREE_SHIP.
  Targeting is the best estimate, not a proven gain.
- **No mechanism found.** Members pay the same shipping fee as non-members on orders under $75, and
  shipping cost and basket size are similar across zones. The member × zone pattern is empirical only.
- **Return timing.** NCM counts only refunds inside the 14-day window (team definition). FREE_SHIP's
  average effect falls from +$3.56 to +$2.87 when all refunds are counted.
- **Projections.** July dollar figures are projections. The holdout is what measures the realized
  uplift.

## Run

```bash
pip install -r requirements.txt
python run_all.py        # backtest -> diagnostics -> July policy -> July checks -> clean selection -> tests  (~3 minutes)
```

To add a model, implement `fit` / `predict_effects` (`uplift/models/base.py`) and register it in
`uplift/models/__init__.py`. Every script picks it up.

```text
uplift/      config, data loading, models/, allocation (cost, holdout, MILP), evaluation (DR), baselines
scripts/     01_backtest.py, 02_segment_diagnostics.py, 03_july_policy.py,
             04_july_generalizability.py, 05_clean_selection.py
tests/       interface, leakage guards, planted-effect recovery, constraint and submission checks
data/        team pipeline master tables and the two earlier July submissions (for comparison)
outputs/     every table quoted above
policy_submission.csv
```
