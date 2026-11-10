"""Does Kalshi's implied dispersion help price the event straddle?

Builds the interquartile range of Kalshi's CPI and payrolls ladders five minutes before
each release, then tests it against the option breakeven and the seller's outcome.
The interquartile range ignores the tail contracts that the favourite-longshot bias distorts.

    python -m src.analysis.kalshi_test --thesis-dir "/path/to/01_Code_and_Data"
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from src.config import RESULTS


def ladder_iqr(strikes: np.ndarray, prob_above: np.ndarray) -> float:
    """Interquartile range from P(outcome > strike). Blank if the ladder does not span both quartiles."""
    order = np.argsort(strikes)
    k = strikes[order]
    survival = np.minimum.accumulate(np.clip(prob_above[order], 0, 1))
    if survival[0] < 0.75 or survival[-1] > 0.25:
        return float("nan")
    # np.interp needs an increasing x, and survival falls with the strike.
    q25, q75 = np.interp([0.75, 0.25], survival[::-1], k[::-1])
    return float(q75 - q25)


def event_iqrs(quotes: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Measure each event's Kalshi dispersion from the last quote per strike, five minutes before the release."""
    rows = []
    for _, ev in events.iterrows():
        g = quotes[(quotes.event_id == ev.event_id) & (quotes.timestamp <= ev.event_time - pd.Timedelta(minutes=5))]
        if g.empty:
            continue
        last = g.sort_values("timestamp").groupby("strike").tail(1)
        rows.append({"event_id": ev.event_id, "event_type": ev.event_type,
                     "iqr": ladder_iqr(last.strike.values.astype(float), last.yes_price.values.astype(float)),
                     "n_strikes": len(last)})
    return pd.DataFrame(rows)


def main() -> None:
    """Test whether Kalshi dispersion explains option breakevens, spot moves or seller gains."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--thesis-dir", type=Path, required=True)
    args = p.parse_args()
    quotes = pd.read_csv(args.thesis_dir / "data" / "kalshi_quotes.csv")
    quotes["timestamp"] = pd.to_datetime(quotes.timestamp, utc=True)
    straddles = pd.read_csv(RESULTS / "event_straddles.csv", parse_dates=["event_time"])
    subset = straddles[straddles.event_type.isin(["CPI", "NFP"])]
    iqrs = event_iqrs(quotes, subset.drop_duplicates("event_id")).dropna(subset=["iqr"])
    iqrs = iqrs[iqrs.iqr > 0].assign(log_iqr=lambda d: np.log(d.iqr))
    iqrs["iqr_z"] = iqrs.groupby("event_type").log_iqr.transform(lambda x: (x - x.mean()) / x.std())
    data = subset.merge(iqrs[["event_id", "iqr_z"]], on="event_id")
    data["log_breakeven"] = np.log(data.breakeven_bp)
    data["log_move"] = np.log(data.abs_move_bp.clip(lower=1))
    groups = data.event_id.astype("category").cat.codes
    rows = []
    for name, y in [("Log option breakeven", "log_breakeven"), ("Log absolute move", "log_move"), ("Seller gain (bp)", "seller_gain_bp")]:
        fit = smf.ols(f"{y} ~ iqr_z + C(event_type) + C(pair)", data=data).fit(cov_type="cluster", cov_kwds={"groups": groups})
        rows.append({"outcome": name, "coef": fit.params["iqr_z"], "se": fit.bse["iqr_z"], "p": fit.pvalues["iqr_z"],
                     "observations": int(fit.nobs), "events": data.event_id.nunique()})
    table = pd.DataFrame(rows)
    table.round(4).to_csv(RESULTS / "kalshi_iqr_test.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
