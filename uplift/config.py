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

SEED = 42
BOOTSTRAP_DRAWS = 2000
