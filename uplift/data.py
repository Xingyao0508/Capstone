"""Load the modeling tables and define the predictor sets.

Inputs are produced by the team's original Steps 01-10 pipeline (earlier contents of
Xingyao0508/Capstone, commit ea950d0; Steps 01-03 and 07):
  data/historical_feature_outcome.parquet  one row per historical assignment:
      43 pre-send features (events strictly before send_ts) + 14-day outcomes
  data/july_features.parquet               the same 43 features for the 2,776 July
      customers, rebuilt with events at or before policy_as_of_ts
      (2025-06-20 scoring cutoff; the CP08 campaign is sent 2025-06-27)
  data/feature_schema.csv                  which columns are predictors
Those steps carry the data-quality tests and the leakage (perturbation) tests.
"""
import numpy as np
import pandas as pd

from .config import ACTIONS, A_INDEX, DATA_DIR, FREE_SHIP_FEE, FREE_SHIP_THRESHOLD

OUTCOME_COLUMNS = {
    "outcome_end_ts", "purchase_14d", "order_count_14d", "gross_revenue_14d", "discount_amount_14d",
    "shipping_revenue_14d", "net_revenue_14d", "cogs_14d", "shipping_cost_14d", "offer_redeemed_14d",
    "refund_amount_applicable", "promo_cost_14d", "promo_cost_inferred", "ncm_14d", "aov_14d",
    "in_window_return_count", "post_window_return_count", "post_window_refund_amount", "ncm_14d_all_returns",
    "promo_cost_14d_upstream",
}


def feature_lists(data_dir=DATA_DIR):
    schema = pd.read_csv(data_dir / "feature_schema.csv")
    schema = schema[~schema["type"].str.contains("id/context")]
    cat = schema.loc[schema["type"].str.contains("categ"), "feature"].tolist()
    num = [f for f in schema["feature"] if f not in cat]
    leaked = (set(num) | set(cat)) & (OUTCOME_COLUMNS | {"offer_type", "assignment_source", "email_delivered"})
    if leaked:
        raise ValueError(f"Outcome or treatment columns registered as predictors: {sorted(leaked)}")
    return num, cat


def add_segments(df):
    """Segment variables used by the segment model (both known before any send)."""
    out = df.copy()
    out["zone_group"] = np.where(out["shipping_zone"].isin(["Zone_1", "Zone_2"]), "Z12", "Z34")
    out["is_member"] = out["is_member"].astype(int)
    return out


def free_ship_promo_cost(offer_type, redeemed, merchandise_total):
    """Walmart-confirmed rule: FREE_SHIP waives the $5.99 standard fee, which applies only when the
    merchandise total is below $75. Realized cost = $5.99 if redeemed and total < $75, else $0."""
    fs = (np.asarray(offer_type) == "FREE_SHIP") & (np.asarray(redeemed) == 1)
    return np.where(fs & (np.asarray(merchandise_total, float) < FREE_SHIP_THRESHOLD), FREE_SHIP_FEE, 0.0)


def apply_free_ship_rule(df):
    """Recompute promo_cost_14d for FREE_SHIP rows from the official rule (merchandise total =
    gross_revenue_14d, merchandise gross before discount). NCM is untouched: net revenue already
    excludes the waived fee, so adding it to NCM would double count. Keeps the upstream value."""
    out = df.copy()
    fs = out["offer_type"] == "FREE_SHIP"
    if (out.loc[fs & (out["offer_redeemed_14d"] == 1), "order_count_14d"] > 1).any():
        raise ValueError("FREE_SHIP rule assumes one order per redeemed assignment")
    out["promo_cost_14d_upstream"] = out["promo_cost_14d"]
    out.loc[fs, "promo_cost_14d"] = free_ship_promo_cost(out.loc[fs, "offer_type"], out.loc[fs, "offer_redeemed_14d"],
                                                         out.loc[fs, "gross_revenue_14d"])
    return out


def load_history(data_dir=DATA_DIR):
    df = pd.read_parquet(data_dir / "historical_feature_outcome.parquet")
    df = apply_free_ship_rule(add_segments(df))
    df["t"] = df["offer_type"].map(A_INDEX)
    if df["t"].isna().any():
        raise ValueError("Unknown offer_type in history")
    df["t"] = df["t"].astype(int)
    return df


def load_exploration(data_dir=DATA_DIR):
    df = load_history(data_dir)
    return df[df["assignment_source"] == "exploration"].reset_index(drop=True)


def load_july(data_dir=DATA_DIR):
    return add_segments(pd.read_parquet(data_dir / "july_features.parquet"))
