"""July / CP08 timing audit (Walmart clarification): June 20 = scoring cutoff, June 27 = send date.

Checks that the July feature table was built at the scoring cutoff and that nothing between the cutoff
and the send leaks in. Metadata checks always run. Raw-event checks run when the supplied raw CSVs are
available (env PROMOPILOT_RAW_DIR, default ../Data next to this repo); they recompute recency features
from raw events at the cutoff and compare them with the July table.
Output: outputs/july_timing_audit.csv
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uplift.config import CAMPAIGN_SEND_TS, OUTPUT_DIR, POLICY_AS_OF_TS, ROOT
from uplift.data import load_july

RAW = Path(os.environ.get("PROMOPILOT_RAW_DIR", ROOT.parent / "Data"))


def main():
    cut, send = pd.Timestamp(POLICY_AS_OF_TS), pd.Timestamp(CAMPAIGN_SEND_TS)
    j = load_july()
    rows = [("scoring cutoff precedes send date", cut < send, f"{cut} < {send}"),
            ("July table policy_as_of_ts == scoring cutoff (June 20)", bool((pd.to_datetime(j.policy_as_of_ts) == cut).all()),
             str(sorted(pd.to_datetime(j.policy_as_of_ts).unique())))]
    for c in [c for c in j.columns if c.startswith("days_since")]:
        rows.append((f"{c} >= 0 (no event after cutoff)", bool((j[c].dropna() >= 0).all()), f"min={j[c].min():.2f}"))
    if RAW.exists():
        camp = pd.read_csv(RAW / "campaigns.csv", parse_dates=["send_ts"]).set_index("campaign_id")
        pop = pd.read_csv(RAW / "policy_scoring_population.csv", parse_dates=["policy_as_of_ts"])
        rows += [("raw campaigns.csv: CP08 send_ts == June 27", camp.loc["CP08_POLICY", "send_ts"] == send, str(camp.loc["CP08_POLICY", "send_ts"])),
                 ("raw scoring population: policy_as_of_ts == June 20", bool((pop.policy_as_of_ts == cut).all()), str(sorted(pop.policy_as_of_ts.astype(str).unique())))]
        ids = set(j.customer_id)
        ws = pd.read_csv(RAW / "web_sessions.csv", parse_dates=["session_ts"]).dropna(subset=["customer_id"])
        ws = ws[ws.customer_id.astype(int).isin(ids)]
        od = pd.read_csv(RAW / "orders.csv", parse_dates=["order_ts"])
        od = od[od.customer_id.isin(ids) & (od.order_status == "completed")]
        ee = pd.read_csv(RAW / "email_events.csv", parse_dates=["event_ts"])
        rt = pd.read_csv(RAW / "returns.csv", parse_dates=["return_ts"])
        gap = lambda ts: int(((ts > cut) & (ts <= send)).sum())
        rows += [("raw web sessions of July customers between June 20 and June 27 (must be excluded)", True, str(gap(ws.session_ts))),
                 ("raw orders / emails / returns between June 20 and June 27", True,
                  f"{gap(od.order_ts)} / {gap(ee.event_ts)} / {gap(rt.return_ts)}")]
        for name, ev, ts, col in [("web", ws, "session_ts", "days_since_last_session"), ("orders", od, "order_ts", "days_since_last_order")]:
            ev = ev.assign(customer_id=ev.customer_id.astype(int))
            last = ev[ev[ts] <= cut].groupby("customer_id")[ts].max()
            expect = ((cut - last).dt.total_seconds() / 86400).reindex(j.customer_id).to_numpy()
            got = j[col].to_numpy(float)
            same = np.allclose(np.nan_to_num(expect, nan=-1), np.nan_to_num(got, nan=-1), atol=1e-6)
            rows.append((f"{col} recomputed from raw {name} events at June 20 matches July table", bool(same),
                         f"{np.isfinite(expect).sum()} customers with events"))
        src = pd.read_csv(RAW / "orders.csv")
        src = src[src.customer_id.isin(ids)]
        rows.append(("July customers' recorded orders are all organic pre-period (none campaign-attributed)",
                     bool((src.order_source == "organic_preperiod").all()), f"latest {pd.to_datetime(src.order_ts).max()}"))
    else:
        rows.append(("raw-event checks", True, f"SKIPPED: raw data not found at {RAW}"))
    audit = pd.DataFrame(rows, columns=["check", "pass", "detail"])
    audit.to_csv(OUTPUT_DIR / "july_timing_audit.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 90)
    print(audit.to_string(index=False))
    assert audit["pass"].all(), audit[~audit["pass"]]


if __name__ == "__main__":
    main()
