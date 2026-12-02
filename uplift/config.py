"""Project constants. Every number that drives a decision lives here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

ACTIONS = ["NO_OFFER", "PCT_10", "PCT_20", "FREE_SHIP"]
A_INDEX = {a: i for i, a in enumerate(ACTIONS)}

# Official July policy constraints (PROJECT_PROMPT.md)
BUDGET = 62_000.0
MAX_OFFER_SHARE = 0.60
MAX_PCT20_SHARE_OF_OFFERS = 0.15
HOLDOUT_SHARE = 0.05

# Rolling backtest: train on every earlier campaign, score the next one
BACKTEST_CAMPAIGNS = ["CP04", "CP05", "CP06", "CP07"]

# Segment model (pre-specified; see README "Why these two variables")
SEGMENT_COLUMNS = ["is_member", "zone_group"]
SHRINKAGE_PSEUDO_COUNT = 200   # cell estimate weight = n / (n + k), pulled toward the pooled ATE

# July / CP08 timing (Walmart clarification): features may use events at or before the scoring
# cutoff; the campaign itself is sent a week later, so any July outcome window would start at the send.
POLICY_AS_OF_TS = "2025-06-20 10:00:00"     # scoring cutoff  (event_ts <= this)
CAMPAIGN_SEND_TS = "2025-06-27 10:00:00"    # CP08 send date  (14-day outcome window would start here)
OUTCOME_WINDOW_DAYS = 14

# FREE_SHIP business rule (Walmart-confirmed): standard shipping is $5.99 when merchandise total < $75.
# Realized FREE_SHIP promo cost = $5.99 if the offer is redeemed on an order below $75, else $0.
FREE_SHIP_FEE = 5.99
FREE_SHIP_THRESHOLD = 75.0

# Two-part model blend (simple specification kept unless validation shows a meaningful, stable gain)
TWO_PART_BLEND = 0.5
BLEND_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]

# Random FREE_SHIP benchmark: Monte Carlo recipient draws (headline uses the exact expected value)
RANDOM_FS_SEEDS = 1000

SEED = 42
BOOTSTRAP_DRAWS = 2000
