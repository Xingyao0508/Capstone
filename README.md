# PromoPilot Uplift: does personalized promotion targeting beat a simple FREE_SHIP policy?

This repo decides which offer each of the 2,776 July (CP08) customers should get: `NO_OFFER`, `PCT_10`, `PCT_20` or `FREE_SHIP`. The goal is the most incremental 14-day net contribution margin (NCM) within Walmart's constraints. This version builds in the sponsor's feedback.

> **The story.** We tested whether personalized promotion targeting creates more incremental NCM than simpler alternatives. Multiple causal and two-part models were evaluated on rolling held-out randomized campaigns, using **incremental policy value, not prediction error,** as the selection criterion. FREE_SHIP emerged as a strong simple benchmark. No personalized model reliably beat it, so the recommended policy stays simple. The model-agnostic ML infrastructure is retained, so future campaigns, richer randomized data and new promotion strategies can be added without rebuilding the system.

## Key facts (Walmart-confirmed)

| Item | Rule used here |
|---|---|
| **June 20, 2025 = scoring cutoff** | July features use only events at or before 2025-06-20 10:00 (`uplift.config.POLICY_AS_OF_TS`) |
| **June 27, 2025 = send date** | CP08 is sent 2025-06-27 10:00 (`CAMPAIGN_SEND_TS`). A July 14-day outcome window would start here |
| **FREE_SHIP cost** | The $5.99 standard fee is waived; it applies only when merchandise total is **below $75** (`uplift.data.free_ship_promo_cost`) |
| **5% holdout** | 139 customers are reserved **at random, before optimization**, and all get NO_OFFER |
| **Allocation** | MILP under all official constraints. Zero use of any offer type is allowed |

`scripts/00_verify_july_timing.py` checks the timing against the raw event files:
- Recency features recomputed at June 20 match the July table exactly.
- 14 returns between June 20 and June 27 are excluded.
- No web, order or email events fall in that gap.

**FREE_SHIP rule impact.** The rule replaces an earlier inferred threshold of $75.08. It changes **0 of 712** historical FREE_SHIP cost values, because no redeemed order fell between $75.00 and $75.08. NCM is unaffected: net revenue already excludes the waived fee.

## Recommendation

**Outcome B: a simpler FREE_SHIP + NO_OFFER policy.**

> Current randomized evidence does not demonstrate a reliable incremental benefit from complex customer-level personalization beyond a simpler FREE_SHIP-focused policy.

| July action | Customers | Who |
|---|---|---|
| FREE_SHIP | 1,665 (the 60% cap) | Random among the 2,637 non-holdout customers |
| NO_OFFER | 1,111 | The rest, including the 139-customer random holdout |
| PCT_10 / PCT_20 | 0 | PCT_20 loses money; PCT_10 is not reliably positive |

- **Projected value:** expected incremental NCM ≈ **$5,900** by the pooled randomized FREE_SHIP effect, or ≈ $4,700 averaged over four independent referees. Expected promotion spend is **$166 of $62,000**.
- **Binding constraint:** the 60% offer cap. The budget is not close to binding.
- **Candidate files** (`outputs/final/`):
  - `policy_submission_current.csv`: the pre-feedback submission (backup).
  - `policy_submission_candidate_simple.csv`: **the selected policy**, now also the root `policy_submission.csv`.
  - `policy_submission_candidate_personalized.csv`: the best personalized alternative. This is the segment rule "FREE_SHIP to non-members, Zones 1–2 first", which reproduces the previous submission.
- **What changed:** the official submission now follows the selected policy. The same 1,665 FREE_SHIP / 1,111 NO_OFFER counts and the same holdout apply, but **970 customers change action**, because recipients are now random rather than segment-targeted.
- **Running the segment rule instead:** it is the best point estimate (see below) and remains a defensible alternative. The July holdout plus a randomized split of the FREE_SHIP arm would measure its value directly.

## How models were compared

- **Data used:** randomized `exploration` rows only (7,527). `business_rule` rows were targeted at the most active customers, which biases naive comparisons.
- **Rolling held-out campaigns:** train CP01–03 and test CP04; train CP01–04 and test CP05; train CP01–05 and test CP06; train CP01–06 and test CP07.
- **What is scored:** each policy is allocated under the official constraints, then scored with a **doubly robust (DR)** estimator on the held-out campaign. A normalized IPW (Hajek) estimate is reported as a sensitivity check.
- **Uncertainty:** customer-cluster bootstrap intervals.
- **The tie-breaking fix:** policies that fill tied slots at random (the segment rules, Constant ATE, random FREE_SHIP) are scored at their **expected value**, not one recipient draw (`uplift.evaluation.expected_policy`).
- **Primary metric:** incremental policy value. RMSE, MAE, purchase average precision and recall are supporting diagnostics only.

Values are incremental NCM per customer versus sending nothing (`outputs/final_policy_selection.csv`).

| Policy | CP04 | CP05 | CP06 | CP07 | **Pooled** | 95% CI | vs random FS (95% CI) | RMSE | Purchase AP | Selected |
|---|---|---|---|---|---|---|---|---|---|---|
| Segment FS-only (member × zone) | 3.84 | 0.88 | 6.74 | 8.81 | **5.10** | 0.43 – 9.46 | +0.77 (−2.25, +3.38) | 62.97 | 0.13 | |
| **Random 60% FREE_SHIP** | 4.97 | −0.46 | 4.60 | 8.02 | **4.33** | 0.79 – 8.05 | — | — | — | **✓** |
| Segment, all actions | 4.17 | −8.30 | 6.74 | 8.81 | 3.00 | −1.35 – 7.23 | −1.34 | 62.97 | 0.13 | |
| Constant ATE | 3.06 | −6.26 | 4.60 | 8.02 | 2.45 | −1.03 – 6.13 | −1.88 | 62.91 | 0.13 | |
| DR-learner | −1.28 | −3.79 | 2.58 | 11.07 | 2.15 | −2.23 – 6.40 | −2.18 | 62.57 | 0.21 | |
| Team two-part XGB (blend 0.5) | 1.95 | −4.67 | 0.00 | 10.65 | 2.02 | −1.18 – 5.18 | −2.31 | 62.09 | 0.23 | |
| Causal Forest | 2.18 | −9.09 | 4.42 | 9.95 | 1.98 | −2.49 – 6.62 | −2.36 | 62.34 | 0.21 | |
| X-learner | −0.69 | −7.45 | 2.92 | 10.29 | 1.33 | −3.03 – 5.89 | −3.01 | 62.46 | 0.21 | |
| T-learner | −0.05 | −6.64 | 1.17 | 10.55 | 1.30 | −3.43 – 6.33 | −3.03 | 62.66 | 0.20 | |
| Team T-learner XGB | −1.52 | −2.44 | 3.20 | 5.56 | 1.21 | −2.99 – 5.27 | −3.12 | 62.69 | 0.19 | |
| S-learner | 2.32 | −4.64 | −6.74 | 10.71 | 0.42 | −3.39 – 4.32 | −3.91 (−6.71, −1.23) | 62.21 | 0.24 | |
| All NO_OFFER (required) | 0 | 0 | 0 | 0 | 0 | — | −4.33 | — | — | |
| Historical mix (required) | 3.03 | −5.16 | −3.70 | 4.77 | −0.21 | −3.04 – 2.45 | −4.54 | — | — | |
| Propensity PCT_10 (required) | 3.11 | −10.74 | −6.53 | 5.03 | −2.17 | −6.61 – 2.00 | −6.51 | — | — | |

**Decision rule** (`uplift/selection.py`):
1. **Reliable** means the pooled CI vs NO_OFFER is above 0 *and* the policy is positive in at least 3 of 4 held-out campaigns. Only **two** policies qualify: Segment FS-only and Random 60% FREE_SHIP.
2. **Best** is the reliable policy with the highest value: Segment FS-only.
3. **Selected** is the *simplest* reliable policy that is not significantly worse than the best. Random FREE_SHIP minus the segment rule is −$0.77 (CI −$3.38 to +$2.25), which is inconclusive, so random FREE_SHIP is selected.
4. **Personalization would be deployed only** if a segment or ML policy beat expected random FREE_SHIP with a CI above 0. None did.

Two more observations from the table:
- **RMSE does not track policy value.** The two-part and S-learner models have the *best* RMSE and purchase AP. The S-learner has the *worst* policy value of all models.
- **None of the seven ML policies is reliably better than sending nothing.**

## Random FREE_SHIP benchmark: the favorable-draw problem, fixed

`scripts/06_random_freeship_benchmark.py`:
- **Headline:** the exact expected value of P(FREE_SHIP) = 0.6, P(NO_OFFER) = 0.4. That is **$4.33** per customer pooled (CI $0.68 to $8.05).
- **Monte Carlo:** 1,000 seeded draws of feasible recipient sets give a pooled mean of **$4.36** and a standard deviation of **$1.57**.
  - 95% of draws fall between $1.43 and $7.50; the full range is −$1.21 to $9.37.
  - Within one campaign the standard deviation is about $3.
  - Seed 42 happens to sit at the 72nd percentile ($5.26).

So any single draw can move a policy's score by several dollars, which is more than the gap between most models. The same problem affected the *models*:
- **Where it came from:** segment rules and Constant ATE break exact ties with one random jitter draw. Scoring that one draw inflated Constant ATE by **+$2.90** per customer on average (up to +$4.94 in one campaign) and the segment rule by **+$1.64** (`outputs/single_draw_vs_expected.csv`).
- **Effect on the old results:** that is why earlier results showed the segment rule at $6.34 and +$2.00 vs random FREE_SHIP. Scored at expected value, it is **$5.10 and +$0.77 (not significant)**.

## Why FREE_SHIP is hard to beat (`scripts/08_why_free_ship.py`)

1. **Strong average economics:**
   - The randomized ATE is FREE_SHIP **+$3.56** (−0.89, 8.01), PCT_10 **−$1.08** (−5.12, 2.96) and PCT_20 **−$6.17** (−9.65, −2.70).
   - FREE_SHIP costs about $0.10 per customer, because most orders already exceed $75. Discounts give away margin on purchases that would happen anyway.
   - FREE_SHIP's effect grew over time: −3.6, −3.3, +2.2, +8.7, +0.2, +7.6 and +12.6 across CP01–CP07.
2. **Too little randomized data for individual effects:**
   - There are about 1,900 rows per action, and a median of **266 per campaign × action**.
   - With an NCM standard deviation of $61, the minimum detectable effect is **$14.9** for one campaign × action contrast, $5.6 pooled, and **$7.9 for a half-vs-half subgroup contrast**. True effects are −$6 to +$4.
3. **Sparse, noisy outcome:**
   - **87.8%** of assignments have NCM = 0.
   - Non-zero NCM has a median of $88, a standard deviation of $130, and a range of −$333 to +$1,052.
4. **Heterogeneity does not replicate:**
   - For every ML model, customers predicted to gain most from FREE_SHIP showed a **smaller** realized effect in the next campaign than those predicted to gain least. The average top-minus-bottom gap ranges from −$3.2 to −$8.2 by model, against a standard error of about $12.5 per campaign.
   - Rank correlations of predicted uplift between models trained through CP05 and through CP06 are only 0.56–0.72, and −0.52 for the two-part model. Across models the median is 0.56.
   - The coarse segment rule is the exception: top beats bottom in 4 of 4 campaigns (+$8.6), still within single-campaign noise.
5. **Simple segments:**
   - Non-members show a positive FREE_SHIP effect in both periods (+$4.3 in CP01–05, +$11.3 in CP06–07).
   - Members, Zones 3–4, and Gold and Silver tiers flip sign between periods.
   - Simple, pre-specified segments are more stable than high-dimensional models. Feature importance is not causal.
6. **Uncertainty:** single-campaign CIs are about ±$7, and policy differences are $0–4. The data cannot rank the top policies.

These are properties of the data, not modelling failures.

## Blending weight 0.5 (`scripts/07_blend_validation.py`)

- **What it is:** the team two-part model predicts NCM = P(purchase) × margin, where margin = **0.5** × regressor prediction + 0.5 × the action's mean purchaser margin. It shrinks a noisy margin model toward the average, so it changes predicted NCM, the treatment effects and the policy.
- **How it was tested:** the pre-specified grid {0, 0.25, 0.5, 0.75, 1} was scored on validation campaigns CP04–CP06 only. CP07 was never used to choose.
- **Result:** **0.5 is retained.** It has the best validation mean (−$0.90). The best alternative (0.75) is −$0.36 (CI −$3.12 to +$2.42) and does not beat 0.5 in every validation campaign.
- **Why CP07 isn't used:** a weight of 0.0 would score highest on CP07 ($10.81), which is exactly the kind of test-set tuning the rule avoids.

## July generalization audit (`scripts/04_july_generalizability.py`)

July customers were **intentionally excluded from historical campaigns**, and the order data records only the organic pre-period (to 2025-01-09) plus campaign-attributed orders. Their missing recent purchases are therefore a **recording / design artifact, not inactivity**. `00_verify_july_timing.py` confirms that every recorded July-customer order is a pre-period order.

| Field group | Shift | Evidence |
|---|---|---|
| Categorical profile (member, tier, zone, region, channel, category) | **Low** | Largest share difference 1.6 points; a classifier on member × zone alone has AUC 0.50 |
| Tenure and web activity (observed) | **High** | Max SMD 0.32 (days since last session, tenure). Tenure is partly mechanical: June 20 is later than every historical send date |
| Email / offer history, 90-day purchases | **High by design** | Email and offer fields are 100% missing for July (40–83% historically); 90-day purchase counts are structurally zero |

- **Overall: moderate shift.** A classifier separates July from history with AUC 0.89 on all features, 0.73 excluding the structural fields, and **0.50** on the variables the segment rule uses.
- **Files:** `outputs/july_generalization_audit.csv`, `july_missingness_shift.csv` (labels each field "observed" vs "structurally unavailable"), `july_shift_conclusion.csv`.

## Limitations

- **Limited heterogeneity:** the data supports average effects well. It does not support customer-level effects.
- **Small randomized sample:** about 1,060 randomized rows per campaign cannot distinguish policies within about $4 of each other.
- **Noisy outcome:** NCM is zero for 88% of rows and heavy-tailed when not.
- **Uncertain individual effects:** model-implied effects are projections, not measured outcomes.
- **July shift:** history fields are structurally missing; FREE_SHIP's effect has grown over time; the CP08 send (June 27) is about 5 weeks after the last historical send (CP07, May 21).
- **Projections only:** July dollar figures are model-based. The 139-customer holdout measures the realized uplift.
- **Return timing:** NCM counts refunds inside the 14-day window only (team definition).
- **Reproducibility:** results match the original repo to within ±$0.11 per customer, except the two XGBoost team models (±$1.9), whose numerics differ slightly by platform. No conclusion changes.

## Model-agnostic interface

Every model implements `fit(X, t, y)`, `predict_effects(X)`, `estimate_effects(X)`, `predict_action_values(X)`, `save(path)`, `load(path)` and `get_metadata()` (`uplift/models/base.py`).

`action_value_frame` turns any model's output into the same table:
- `customer_id`;
- `predicted_ncm_<action>` for all four actions;
- `incremental_ncm_<action>` for the three offers.

Effect-only models (segment, Constant ATE, DR, causal forest, X) produce potential outcomes through a documented baseline adapter. To add a model, implement the interface and register it in `uplift/models/__init__.py`. Every script picks it up.

## Run

```bash
pip install -r requirements.txt
python run_all.py   # 00 timing -> 01 backtest -> 02, 04, 05 diagnostics -> 06 random FS -> 07 blend -> 08 why -> 09 selection -> 03 July deployment -> tests
```

`run_all.py` takes about 15 minutes on a laptop. The raw-data timing checks need the supplied CSVs in `../Data`, or a folder set with `PROMOPILOT_RAW_DIR`; without them those checks are skipped.

```text
uplift/      config (dates, FREE_SHIP rule, constraints), data, models/ (common interface), allocation (cost, holdout, MILP),
             evaluation (DR, Hajek, expected policy, Monte Carlo), selection (decision rule), baselines
scripts/     00-09 (see run order above)
tests/       test_core.py (original), test_feedback.py (timing, FREE_SHIP rule, interface, benchmark, holdout, MILP, selection, submissions)
data/        master tables from the team's original Steps 01-10 pipeline (the earlier contents of this repo, commit ea950d0) and the earlier July submissions
outputs/     every table quoted above; outputs/final/ candidate submissions; outputs/figures/
policy_submission.csv   the official submission (selected policy)
```
