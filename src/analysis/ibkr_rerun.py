"""Rerun the main tests with IBKR spot in place of the main series, which has gaps away from events.

IBKR one-minute mids cover every week of the sample but cannot be republished, so this is a check
and the main results stay on the public series.

    python -m src.analysis.ibkr_rerun
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.event_study import Spec, cluster_fit, event_straddles, pooled_units, straddle_summary
from src.analysis.further_tests import EVENT_TYPES, event_variance, expiry_panel, hedged_gains
from src.analysis.straddle_checks import load_inputs
from src.config import PAIRS, RESULTS
from src.data.build_spot import ibkr_mids

CONTROLS = "np.log(days) + C(pair)"
KEYS = ["pair", "trade_date", "expiry_date"]


def source_results(label: str, options: dict, bars: dict, events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The main estimates on one spot series, as one row per estimate, plus the units behind them."""
    trades, units = pooled_units(options, bars, events, Spec())
    rows = []
    fit = cluster_fit(f"log_vr ~ has_event + {CONTROLS}", units)
    rows.append({"estimate": "Log variance ratio, event effect", "value": fit.params["has_event"], "se": fit.bse["has_event"], "n": len(units)})
    gains = hedged_gains(trades, bars)
    fit = cluster_fit(f"gain_bp ~ has_event + {CONTROLS}", gains)
    rows.append({"estimate": "Hedged gain, event effect (bp)", "value": fit.params["has_event"], "se": fit.bse["has_event"], "n": len(gains)})
    fit = cluster_fit("gain_bp ~ 1", gains)
    rows.append({"estimate": "Hedged gain, all options (bp)", "value": fit.params.iloc[0], "se": fit.bse.iloc[0], "n": len(gains)})
    variance = event_variance(expiry_panel(trades))
    for kind in EVENT_TYPES:
        r = variance[(variance.pair == "All pairs") & (variance.event_type == kind)].iloc[0]
        rows.append({"estimate": f"Priced minus realised per release, {kind} (bp2)", "value": r.gap_bp2, "se": r.gap_se, "n": r.units})
    summary = straddle_summary(event_straddles(trades, events))
    for group in ["All", "EURUSD", "GBPUSD", "USDJPY"]:
        r = summary[summary.group == group].iloc[0]
        rows.append({"estimate": f"Straddle seller gain, {group} (bp)", "value": r.seller_gain_bp, "se": r.se, "n": r.n})
    return pd.DataFrame(rows).assign(source=label), units


def main() -> None:
    """Compare the main estimates on the two spot series, then on the units both can price."""
    options, bars, events = load_inputs()
    ibkr = {name: ibkr_mids(name) for name in PAIRS}
    main_rows, main_units = source_results("Main series", options, bars, events)
    ibkr_rows, ibkr_units = source_results("IBKR", options, ibkr, events)
    table = main_rows.merge(ibkr_rows, on="estimate", suffixes=("_main", "_ibkr"))
    table = table[["estimate", "value_main", "se_main", "n_main", "value_ibkr", "se_ibkr", "n_ibkr"]]
    table.round(4).to_csv(RESULTS / "ibkr_rerun.csv", index=False)
    print(table.round(3).to_string(index=False))

    both = main_units[KEYS + ["log_vr", "has_event", "days", "expiry_week", "coverage"]].merge(ibkr_units[KEYS + ["log_vr"]], on=KEYS, suffixes=("_main", "_ibkr"))
    fit = cluster_fit(f"log_vr_ibkr ~ has_event + {CONTROLS}", both)
    same = pd.Series({"units_in_both": len(both), "units_only_main": len(main_units) - len(both), "units_only_ibkr": len(ibkr_units) - len(both),
                      "correlation_log_vr": both.log_vr_main.corr(both.log_vr_ibkr), "mean_log_vr_gap": (both.log_vr_main - both.log_vr_ibkr).mean(),
                      "event_effect_on_shared_units": fit.params["has_event"], "se_on_shared_units": fit.bse["has_event"]})
    lost = ibkr_units[ibkr_units.merge(main_units[KEYS], on=KEYS, how="left", indicator=True)._merge.values == "left_only"]
    same["share_with_event_only_ibkr"] = lost.has_event.mean() if len(lost) else np.nan
    same["share_with_event_main"] = main_units.has_event.mean()
    gap = (both.log_vr_main - both.log_vr_ibkr).groupby(pd.cut(both.coverage, [0, 0.8, 0.9, 0.95, 1.0])).agg(["size", "mean"])
    same.round(4).to_csv(RESULTS / "ibkr_rerun_shared.csv", header=["value"])
    print(same.round(4).to_string())
    print(gap.round(3).to_string())


if __name__ == "__main__":
    main()
