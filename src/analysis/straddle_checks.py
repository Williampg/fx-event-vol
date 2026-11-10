"""Stress tests for the event straddle result, especially the GBP/USD seller gain.

    python -m src.analysis.straddle_checks
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.analysis.event_study import Spec, event_straddles, load_options, pooled_units, straddle_summary
from src.config import PAIRS, PROCESSED, REFERENCE, RESULTS

PLACEBO_HOUR = pd.Timedelta(hours=13, minutes=30)
SPLIT = "2025-09-01"
NEW_EVENTS_FROM = pd.Timestamp("2026-07-04", tz="UTC")  # after the thesis data, so unseen when the leads were found


def load_inputs():
    """Load options, spot and the events inside the sample window."""
    start = pd.Timestamp("2024-11-01", tz="UTC")
    options = {n: load_options(p) for n, p in PAIRS.items()}
    options = {k: v[v.executed >= start] for k, v in options.items()}
    bars = {n: pd.read_parquet(PROCESSED / f"spot_{n}.parquet") for n in PAIRS}
    events = pd.read_csv(REFERENCE / "events.csv")
    events["event_time"] = pd.to_datetime(events.event_time, utc=True)
    last = min(b.timestamp.max() for b in bars.values())
    return options, bars, events[(events.event_time >= start) & (events.event_time <= last)].reset_index(drop=True)


def placebo(trades: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """The same straddle on days at least three calendar days from any release."""
    event_days = set(events.event_time.dt.normalize())
    days = sorted(set(trades.executed.dt.normalize()))
    rows = []
    for pair, df in trades.groupby("pair"):
        for day in days:
            if any(abs((day - e).days) <= 2 for e in event_days):
                continue
            t0 = day + PLACEBO_HOUR
            near = df[(df.executed < t0) & (df.executed >= t0 - pd.Timedelta(hours=24)) & (df.expiry > t0) & (df.days <= 4)]
            if near.empty:
                continue
            g = near[near.expiry == near.expiry.min()]
            rows.append({"pair": pair, "breakeven_bp": math.sqrt(2 / math.pi) * math.sqrt(g.implied_var.median()) * 1e4,
                         "abs_move_bp": abs(g.log_return.median()) * 1e4})
    out = pd.DataFrame(rows)
    out["seller_gain_bp"] = out.breakeven_bp - out.abs_move_bp
    return out


def event_share(straddles: pd.DataFrame) -> pd.DataFrame:
    """The event straddles' gain as a share of breakeven, so they compare with placebo days of a lower breakeven."""
    rows = []
    for pair, g in straddles.groupby("pair"):
        rows.append({"pair": f"{pair} (event)", "n": len(g), "breakeven_bp": g.breakeven_bp.mean(), "abs_move_bp": g.abs_move_bp.mean(), "seller_gain_bp": g.seller_gain_bp.mean(),
                     "se": g.seller_gain_bp.std() / np.sqrt(len(g)), "share_of_breakeven": g.seller_gain_bp.mean() / g.breakeven_bp.mean()})
    return pd.DataFrame(rows)


def main() -> None:
    """Stress-test the GBP/USD result, run the no-event placebo and compare implied vol by premium currency."""
    options, bars, events = load_inputs()
    trades, _ = pooled_units(options, bars, events, Spec())
    straddles = event_straddles(trades, events)

    rows = []
    gbp = straddles[straddles.pair == "GBPUSD"]
    for label, g in [("Up to August 2025", gbp[gbp.event_time < SPLIT]), ("From September 2025", gbp[gbp.event_time >= SPLIT])]:
        rows.append({"check": label, "n": len(g), "seller_gain_bp": g.seller_gain_bp.mean(),
                     "t": g.seller_gain_bp.mean() / (g.seller_gain_bp.std() / np.sqrt(len(g)))})
    tight, _ = pooled_units(options, bars, events, Spec(max_moneyness=0.25))
    row = straddle_summary(event_straddles(tight, events)).set_index("group").loc["GBPUSD"]
    rows.append({"check": "Closest to the money only", "n": row.n, "seller_gain_bp": row.seller_gain_bp, "t": row.t})
    wide = straddles.pivot(index="event_id", columns="pair", values="seller_gain_bp").dropna()
    diff = wide.GBPUSD - wide.EURUSD
    rows.append({"check": "Minus EUR/USD on the same events", "n": len(diff), "seller_gain_bp": diff.mean(),
                 "t": diff.mean() / (diff.std() / np.sqrt(len(diff)))})
    checks = pd.DataFrame(rows)
    checks.round(3).to_csv(RESULTS / "gbp_checks.csv", index=False)
    print(checks.round(2).to_string(index=False))

    fresh = straddles[straddles.event_time >= NEW_EVENTS_FROM]
    if len(fresh):  # empty until spot prices reach past the thesis data
        new = straddle_summary(fresh)
        new.round(3).to_csv(RESULTS / "new_events_straddles.csv", index=False)
        print(new.round(2).to_string(index=False))

    prints = straddles.groupby("pair").prints.median().rename("median_prints_per_event")
    prints.to_csv(RESULTS / "prints_per_event.csv")
    print(prints.to_string())

    p = placebo(trades, events)
    table = p.groupby("pair", as_index=False).agg(n=("seller_gain_bp", "size"), breakeven_bp=("breakeven_bp", "mean"),
                                                  abs_move_bp=("abs_move_bp", "mean"), seller_gain_bp=("seller_gain_bp", "mean"),
                                                  gain_sd=("seller_gain_bp", "std"))
    # Placebo days overlap in their option lives, so this standard error is a lower bound.
    table["se"] = table.gain_sd / np.sqrt(table.n)
    table = table.drop(columns="gain_sd")
    table["share_of_breakeven"] = table.seller_gain_bp / table.breakeven_bp
    table = pd.concat([table, event_share(straddles)], ignore_index=True)
    table.round(3).to_csv(RESULTS / "placebo_straddles.csv", index=False)
    print(table.round(2).to_string(index=False))

    x = trades.assign(bucket=pd.cut(trades.days, [0, 2, 4, 7, 14.01], labels=["Up to 2", "2-4", "4-7", "7-14"]),
                      paid_in=np.where(trades.apply(lambda r: r.premium_ccy == PAIRS[r.pair].quote, axis=1), "Quote", "Base"))
    iv = x.groupby(["pair", "bucket", "paid_in"], observed=True).iv.median().mul(100).unstack().round(2)
    iv.to_csv(RESULTS / "iv_by_premium_currency.csv")


if __name__ == "__main__":
    main()
