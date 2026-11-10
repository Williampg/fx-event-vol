"""The further tests set out in reference/test_plan.md, written before any of them was run.

Event variance compares options on the same pair and day with different expiries, after
Dubinsky, Johannes, Kaeck and Seeger (2019), so it does not rely on an event dummy. Delta-hedged
gains, after Bakshi and Kapadia (2003) and Low and Zhang (2005), remove the direction of spot.
The wild cluster bootstrap gives more reliable p-values with few expiry weeks.

    python -m src.analysis.further_tests
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import patsy
import statsmodels.formula.api as smf
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

from src.analysis.event_study import Spec, cluster_fit, event_straddles, pooled_units, price_trades, build_realised, straddle_summary, tag_events, load_foreign_decisions
from src.analysis.straddle_checks import load_inputs
from src.config import PAIRS, RESULTS

SEED = 20261103
N_BOOT = 9999
HEDGE_MINUTES = 60
EVENT_TYPES = ["CPI", "NFP", "FOMC"]
WINDOW = (-5, 60)  # minutes around a release counted as its realised variance
EQUIVALENCE_SHARE = 0.25  # a premium inside this share of the priced variance counts as no premium, per the test plan
Z90, Z95 = 1.645, 1.96


def weekday_time(start: pd.Series, end: pd.Series) -> np.ndarray:
    """Weekdays between two times, so that a weekend does not count as trading time."""
    d0 = start.dt.tz_localize(None)
    d1 = end.dt.tz_localize(None)
    whole = np.busday_count(d0.values.astype("datetime64[D]"), d1.values.astype("datetime64[D]"))
    fraction = lambda d: (d - d.dt.normalize()).dt.total_seconds().values / 86400
    return np.maximum(whole + fraction(d1) - fraction(d0), 0.05)


def expiry_panel(trades: pd.DataFrame) -> pd.DataFrame:
    """One row per pair, trade date and expiry, keeping only days with at least two expiries to compare."""
    d = trades.assign(trade_date=trades.executed.dt.date.astype(str), expiry_week=trades.expiry_date.dt.strftime("%G-%V"),
                      weekdays=weekday_time(trades.executed, trades.expiry))
    u = d.groupby(["pair", "trade_date", "expiry_date"], as_index=False).agg(
        implied_var=("implied_var", "median"), realised_var=("realised_var", "median"), weekdays=("weekdays", "median"),
        n_CPI=("n_CPI", "max"), n_NFP=("n_NFP", "max"), n_FOMC=("n_FOMC", "max"), n_foreign=("n_foreign", "max"), expiry_week=("expiry_week", "first"))
    u = u[u.realised_var > 0]
    u["day_id"] = u.pair + "|" + u.trade_date
    return u[u.groupby("day_id").expiry_date.transform("size") >= 2].copy()


def event_variance(u: pd.DataFrame, with_foreign: bool = False) -> pd.DataFrame:
    """The variance priced and realised per release, comparing expiries on the same pair and day.

    Total variance is base variance times weekdays plus a lump for each release inside the
    option's life. Dividing by weekdays and removing each pair-day's mean leaves the lump.
    With `with_foreign`, decisions by the other currency's central bank get a lump of their own.
    """
    d = u.assign(iv_per_day=u.implied_var / u.weekdays * 1e8, rv_per_day=u.realised_var / u.weekdays * 1e8, log_t=np.log(u.weekdays))
    for kind in EVENT_TYPES:
        d[f"x_{kind}"] = d[f"n_{kind}"] / d.weekdays
    d["gap_per_day"] = d.iv_per_day - d.rv_per_day
    extra = ["x_foreign"] if with_foreign else []
    if with_foreign:
        d["x_foreign"] = d.n_foreign / d.weekdays
    xs = [f"x_{k}" for k in EVENT_TYPES] + extra + ["log_t"]
    cols = ["iv_per_day", "rv_per_day", "gap_per_day"] + xs
    d[cols] = d[cols] - d.groupby("day_id")[cols].transform("mean")
    rows = []
    for label, sample in [("All pairs", d)] + list(d.groupby("pair")):
        fits = {y: cluster_fit(f"{y} ~ {' + '.join(xs)} - 1", sample) for y in ("iv_per_day", "rv_per_day", "gap_per_day")}
        for kind in EVENT_TYPES + (["foreign"] if with_foreign else []):
            term = f"x_{kind}"
            priced, realised, gap = (fits[y].params[term] for y in ("iv_per_day", "rv_per_day", "gap_per_day"))
            rows.append({"pair": label, "event_type": kind, "priced_bp2": priced, "priced_se": fits["iv_per_day"].bse[term], "priced_move_bp": np.sqrt(max(priced, 0)),
                         "realised_bp2": realised, "realised_se": fits["rv_per_day"].bse[term], "gap_bp2": gap, "gap_se": fits["gap_per_day"].bse[term],
                         "gap_p": fits["gap_per_day"].pvalues[term], "units": int(fits["gap_per_day"].nobs), "pair_days": sample.day_id.nunique(), "clusters": sample.expiry_week.nunique()})
    return pd.DataFrame(rows)


def realised_event_variance(bars: dict[str, pd.DataFrame], events: pd.DataFrame) -> pd.DataFrame:
    """Five-minute variance in the window around each release, above the same clock time on other days."""
    rows = []
    for pair, b in bars.items():
        mid = b.set_index("timestamp").mid.resample("5min").last().dropna()
        square = (np.log(mid).diff() * 1e4).pow(2).dropna()
        for kind, g in events.groupby("event_type"):
            totals = []
            for t in g.event_time:
                inside = square[(square.index > t + pd.Timedelta(minutes=WINDOW[0])) & (square.index <= t + pd.Timedelta(minutes=WINDOW[1]))]
                if len(inside) >= 8:
                    totals.append(inside.sum())
            event_days = set(events.event_time.dt.normalize())
            hour, minute = g.event_time.iloc[0].hour, g.event_time.iloc[0].minute
            ordinary = square[~square.index.normalize().isin(event_days) & (square.index.dayofweek < 5)]
            clock = (ordinary.index.hour * 60 + ordinary.index.minute) - (hour * 60 + minute)
            per_slot = ordinary[(clock > WINDOW[0]) & (clock <= WINDOW[1])]
            normal = per_slot.mean() * (WINDOW[1] - WINDOW[0]) / 5
            rows.append({"pair": pair, "event_type": kind, "events": len(totals), "window_variance_bp2": np.mean(totals), "ordinary_bp2": normal,
                         "excess_bp2": np.mean(totals) - normal, "excess_se": np.std(totals, ddof=1) / np.sqrt(len(totals))})
    return pd.DataFrame(rows)


def delta_hedged_gain(path: np.ndarray, steps: np.ndarray, strike: float, premium: float, vol: float, r_quote: float, r_base: float, is_call: bool) -> float:
    """A buyer's gain from an option hedged at each point, in quote currency per unit of base.

    `path` holds spot from trade to expiry and `steps` the years left at each point, ending at
    zero. The buyer pays the premium with borrowed money and shorts delta units of base, which
    earn the base rate and are funded at the quote rate.
    """
    left = steps[:-1]
    sd = vol * np.sqrt(left)
    d1 = (np.log(path[:-1] / strike) + (r_quote - r_base) * left) / sd + 0.5 * sd
    delta = np.exp(-r_base * left) * (norm.cdf(d1) if is_call else norm.cdf(d1) - 1)
    dt = left - steps[1:]
    hedge = np.sum(delta * (np.diff(path) + path[:-1] * (r_base - r_quote) * dt))
    payoff = max(path[-1] - strike, 0.0) if is_call else max(strike - path[-1], 0.0)
    return payoff - premium * (1 + r_quote * steps[0]) - hedge


def hedged_gains(trades: pd.DataFrame, bars: dict[str, pd.DataFrame], minutes: int = HEDGE_MINUTES) -> pd.DataFrame:
    """Each trade's delta-hedged gain in basis points of spot, collapsed to one row per pair, day and expiry."""
    out = []
    for pair, df in trades.groupby("pair"):
        grid = bars[pair].set_index("timestamp").mid.resample(f"{minutes}min", label="right", closed="left").last().ffill()
        times, levels = grid.index.values, grid.values
        gains = np.empty(len(df))
        for i, r in enumerate(df.itertuples()):
            lo, hi = np.searchsorted(times, np.datetime64(r.executed.tz_localize(None)), side="right"), np.searchsorted(times, np.datetime64(r.expiry.tz_localize(None)))
            path = np.concatenate(([r.spot], levels[lo:hi], [r.spot_end]))
            seconds = np.concatenate(([0.0], (times[lo:hi] - np.datetime64(r.executed.tz_localize(None))) / np.timedelta64(1, "s"), [r.t * 365 * 86400]))
            steps = np.maximum(r.t - seconds / (365 * 86400), 0.0)
            steps[-1] = 0.0
            keep = np.concatenate((steps[:-1] > 1e-6, [True]))
            gains[i] = delta_hedged_gain(path[keep], steps[keep], r.strike, r.unit_price, r.iv, r.r_quote, r.r_base, bool(r.is_base_call)) / r.spot * 1e4
        out.append(df.assign(gain_bp=gains))
    d = pd.concat(out, ignore_index=True)
    d = d.assign(trade_date=d.executed.dt.date.astype(str), expiry_week=d.expiry_date.dt.strftime("%G-%V"))
    return d.groupby(["pair", "trade_date", "expiry_date"], as_index=False).agg(
        gain_bp=("gain_bp", "median"), days=("days", "median"), has_event=("has_event", "max"), n_CPI=("n_CPI", "max"), n_NFP=("n_NFP", "max"),
        n_FOMC=("n_FOMC", "max"), expiry_week=("expiry_week", "first"), straddle_breakeven_bp=("implied_var", lambda v: np.sqrt(2 / np.pi) * np.sqrt(v.median()) * 1e4))


def wild_cluster_p(data: pd.DataFrame, y: str, term: str, controls: str, rng: np.random.Generator, draws: int = N_BOOT) -> float:
    """Restricted wild cluster bootstrap p-value with Rademacher weights, for one coefficient."""
    d = data.reset_index(drop=True)
    Z = np.asarray(patsy.dmatrix(controls, d))
    Q, _ = np.linalg.qr(Z)
    project = lambda v: v - Q @ (Q.T @ v)
    x = project(d[term].values.astype(float))
    target = d[y].values.astype(float)
    restricted = project(target)
    groups = d.expiry_week.astype("category").cat.codes.values
    n_groups = groups.max() + 1
    xx = x @ x
    scale = n_groups / (n_groups - 1) * (len(d) - 1) / (len(d) - Z.shape[1] - 1)

    def t_stat(values: np.ndarray) -> float:
        """The t-statistic for the term with cluster-robust errors."""
        beta = x @ values / xx
        scores = np.bincount(groups, weights=x * (values - beta * x), minlength=n_groups)
        return beta / np.sqrt(scale * (scores @ scores)) * xx

    actual = t_stat(restricted)
    hits = 0
    for _ in range(draws):
        signs = rng.choice([-1.0, 1.0], size=n_groups)
        hits += abs(t_stat(project(restricted * signs[groups]))) >= abs(actual)
    return (hits + 1) / (draws + 1)


def equivalence(variance: pd.DataFrame) -> pd.DataFrame:
    """Is each premium inside the plan's bound? Two one-sided tests at 5% are the same as a 90% interval inside it."""
    d = variance.copy()
    d["bound_bp2"] = EQUIVALENCE_SHARE * d.priced_bp2.clip(lower=0)
    d["low90"], d["high90"] = d.gap_bp2 - Z90 * d.gap_se, d.gap_bp2 + Z90 * d.gap_se
    d["low95"], d["high95"] = d.gap_bp2 - Z95 * d.gap_se, d.gap_bp2 + Z95 * d.gap_se
    d["half_width_share_of_priced"] = Z95 * d.gap_se / d.priced_bp2.clip(lower=1)
    inside = (d.low90 >= -d.bound_bp2) & (d.high90 <= d.bound_bp2)
    apart = (d.low95 > 0) | (d.high95 < 0)
    d["verdict"] = np.select([inside, apart], ["No premium, within the bound", "Premium differs from zero"], "Inconclusive")
    return d


def same_day_effect(units: pd.DataFrame) -> pd.Series:
    """The event effect comparing only expiries on the same pair and trade date, which removes each day's level of volatility."""
    d = units.assign(day=units.pair + units.trade_date, ld=np.log(units.days))
    d = d[d.groupby("day").has_event.transform("nunique") == 2].copy()
    for c in ["log_vr", "has_event", "ld"]:
        d[f"{c}_w"] = d[c] - d.groupby("day")[c].transform("mean")
    m = cluster_fit("log_vr_w ~ has_event_w + ld_w - 1", d)
    return pd.Series({"units": len(d), "pair_days": d.day.nunique(), "coef": m.params["has_event_w"], "se": m.bse["has_event_w"], "p": m.pvalues["has_event_w"]})


def month_block_se(data: pd.DataFrame, formula: str, term: str, rng: np.random.Generator, draws: int = 400) -> float:
    """Standard error from resampling whole expiry months, a second check on overlapping option lives."""
    blocks = {m: g for m, g in data.groupby(data.expiry_date.astype(str).str[:7])}
    names = np.array(sorted(blocks))
    estimates = [smf.ols(formula, data=pd.concat([blocks[m] for m in rng.choice(names, len(names))])).fit().params[term] for _ in range(draws)]
    return float(np.std(estimates, ddof=1))


def premium_measures(units: pd.DataFrame, gains: dict[str, pd.DataFrame], label: str) -> pd.DataFrame:
    """The general premium under each measure, since a mean of vols, a median and a mean of variances answer different questions."""
    rows = []
    for group, u in [("No event", units[units.has_event == 0]), ("Any event", units[units.has_event == 1])]:
        flag = int(group == "Any event")
        for name, y in [("Implied minus realised vol (vol points)", "vol_gap"), ("Mean realised over implied variance", "variance_ratio"), ("Mean squared move over implied variance", "squared_ratio")]:
            m = cluster_fit(f"{y} ~ 1", u)
            rows.append({"prints": label, "group": group, "measure": name, "estimate": m.params.iloc[0], "se": m.bse.iloc[0]})
        rows.append({"prints": label, "group": group, "measure": "Median realised over implied variance", "estimate": u.variance_ratio.median(), "se": np.nan})
        for hedging, g in gains.items():
            m = cluster_fit("gain_bp ~ 1", g[g.has_event == flag])
            rows.append({"prints": label, "group": group, "measure": f"Buyer's hedged gain, {hedging} (bp)", "estimate": m.params.iloc[0], "se": m.bse.iloc[0]})
    return pd.DataFrame(rows)


def smile_check(options: dict, bars: dict, events: pd.DataFrame) -> pd.DataFrame:
    """Do event options carry more smile? Wing volatility over at-the-money, for options up to a week, by pair and day.

    If event options have fatter tails, at-the-money variance understates what they price,
    and more so than for other options, which could hide an event premium.
    """
    # All prints, because wing options mostly trade as legs of risk reversals and strangles.
    wide = Spec(max_moneyness=2.0, max_days=7, all_prints=True)
    decisions = load_foreign_decisions()
    frames = []
    for pair in PAIRS.values():
        mid, cum_rv = build_realised(bars[pair.name], wide.bar_minutes)
        minute_mid = bars[pair.name].set_index("timestamp")["mid"].sort_index()
        frames.append(tag_events(price_trades(options[pair.name], pair, mid, cum_rv, wide, minute_mid), events, decisions.loc[decisions.pair == pair.name, "event_time"]))
    d = pd.concat(frames, ignore_index=True)
    d["trade_date"], d["expiry_week"] = d.executed.dt.date.astype(str), d.expiry_date.dt.strftime("%G-%V")
    d["band"] = np.select([d.moneyness.abs() <= 0.5, d.moneyness.abs() >= 1.0], ["atm", "wing"], "middle")
    cells = d[d.band != "middle"].groupby(["pair", "trade_date", "expiry_date", "band"], as_index=False).agg(iv=("iv", "median"), has_event=("has_event", "max"), expiry_week=("expiry_week", "first"), days=("days", "median"))
    wide_cells = cells.pivot_table(index=["pair", "trade_date", "expiry_date", "has_event", "expiry_week", "days"], columns="band", values="iv").dropna().reset_index()
    wide_cells["curvature"] = (wide_cells.wing - wide_cells.atm) * 100
    rows = []
    for group, g in [("No event", wide_cells[wide_cells.has_event == 0]), ("Any event", wide_cells[wide_cells.has_event == 1])]:
        m = cluster_fit("curvature ~ 1", g)
        rows.append({"group": group, "units": len(g), "wing_minus_atm_vol_pts": m.params.iloc[0], "se": m.bse.iloc[0], "atm_vol": g.atm.median() * 100})
    m = cluster_fit("curvature ~ has_event + np.log(days) + C(pair)", wide_cells)
    rows.append({"group": "Event effect, with tenor and pair", "units": len(wide_cells), "wing_minus_atm_vol_pts": m.params["has_event"], "se": m.bse["has_event"], "atm_vol": np.nan})
    return pd.DataFrame(rows)


def execution_cost(trades: pd.DataFrame) -> pd.DataFrame:
    """A rough cost from how far prints of the same option in the same hour sit from their median."""
    d = trades.assign(hour=trades.executed.dt.floor("h"))
    keys = ["pair", "hour", "expiry_date", "strike"]
    d = d[d.groupby(keys).iv.transform("size") >= 2].copy()
    d["dev_vol"] = (d.iv - d.groupby(keys).iv.transform("median")).abs()
    d = d[d.dev_vol > 0]
    # At the money, a change of one in vol moves a straddle by about 0.8 * sqrt(t) of spot.
    d["straddle_half_spread_bp"] = d.dev_vol * 0.8 * np.sqrt(d.t) * 1e4
    return d.groupby("pair", as_index=False).agg(comparable_prints=("iv", "size"), median_dev_vol_pts=("dev_vol", lambda v: v.median() * 100),
                                                 median_straddle_half_spread_bp=("straddle_half_spread_bp", "median"), median_days=("days", "median"))


def main() -> None:
    """Run the planned tests and save every table."""
    rng = np.random.default_rng(SEED)
    options, bars, events = load_inputs()
    trades, units = pooled_units(options, bars, events, Spec())
    print("sample", units.trade_date.min(), units.trade_date.max(), "units", len(units), "events", len(events), flush=True)

    variance = event_variance(expiry_panel(trades))
    variance.round(4).to_csv(RESULTS / "further_event_variance.csv", index=False)
    print(variance.round(2).to_string(index=False), flush=True)
    realised = realised_event_variance(bars, events)
    realised.round(3).to_csv(RESULTS / "further_realised_window.csv", index=False)
    print(realised.round(1).to_string(index=False), flush=True)

    gains = hedged_gains(trades, bars)
    gains.round(4).to_csv(RESULTS / "further_hedged_units.csv", index=False)
    rows = []
    for name, g in [("All pairs", gains)] + list(gains.groupby("pair")):
        controls = "np.log(days) + C(pair)" if name == "All pairs" else "np.log(days)"
        m = cluster_fit(f"gain_bp ~ has_event + {controls}", g)
        none, some = g[g.has_event == 0], g[g.has_event == 1]
        mean_none, mean_some = cluster_fit("gain_bp ~ 1", none), cluster_fit("gain_bp ~ 1", some)
        rows.append({"pair": name, "units": len(g), "mean_no_event_bp": mean_none.params.iloc[0], "se_no_event": mean_none.bse.iloc[0], "mean_event_bp": mean_some.params.iloc[0], "se_event": mean_some.bse.iloc[0],
                     "event_effect_bp": m.params["has_event"], "effect_se": m.bse["has_event"], "effect_p": m.pvalues["has_event"], "wild_p": wild_cluster_p(g, "gain_bp", "has_event", controls, rng)})
    hedged = pd.DataFrame(rows)
    hedged.round(4).to_csv(RESULTS / "further_hedged_gains.csv", index=False)
    print(hedged.round(3).to_string(index=False), flush=True)

    base = "np.log(days) + C(pair)"
    # The result should not depend on how often the option is hedged.
    checks = []
    for minutes, label in [(15, "Every 15 minutes"), (60, "Every hour"), (1440, "Once a day")]:
        g = gains if minutes == HEDGE_MINUTES else hedged_gains(trades, bars, minutes)
        m, none = cluster_fit(f"gain_bp ~ has_event + {base}", g), cluster_fit("gain_bp ~ 1", g[g.has_event == 0])
        checks.append({"hedging": label, "mean_no_event_bp": none.params.iloc[0], "se": none.bse.iloc[0], "event_effect_bp": m.params["has_event"], "effect_se": m.bse["has_event"], "effect_p": m.pvalues["has_event"]})
    frequency = pd.DataFrame(checks)
    frequency.round(4).to_csv(RESULTS / "further_hedge_frequency.csv", index=False)
    print(frequency.round(3).to_string(index=False), flush=True)
    half = gains.trade_date.sort_values().iloc[len(gains) // 2]
    periods = []
    for label, g in [("First half", gains[gains.trade_date < half]), ("Second half", gains[gains.trade_date >= half])]:
        m = cluster_fit("gain_bp ~ 1", g)
        periods.append({"period": label, "from": g.trade_date.min(), "to": g.trade_date.max(), "units": len(g), "mean_gain_bp": m.params.iloc[0], "se": m.bse.iloc[0]})
    pd.DataFrame(periods).round(4).to_csv(RESULTS / "further_hedged_periods.csv", index=False)
    print(pd.DataFrame(periods).round(3).to_string(index=False), flush=True)

    main_fit = cluster_fit(f"log_vr ~ has_event + {base}", units)
    wild = pd.DataFrame([{"test": "Log variance ratio, event effect", "coef": main_fit.params["has_event"], "se": main_fit.bse["has_event"], "cluster_p": main_fit.pvalues["has_event"],
                          "wild_p": wild_cluster_p(units, "log_vr", "has_event", base, rng), "clusters": units.expiry_week.nunique()}])
    wild.round(4).to_csv(RESULTS / "further_wild_bootstrap.csv", index=False)
    print(wild.round(3).to_string(index=False), flush=True)

    cost = execution_cost(trades)
    cost.round(3).to_csv(RESULTS / "further_execution_cost.csv", index=False)
    print(cost.round(2).to_string(index=False), flush=True)

    # Added after the first results, per the test plan: bounds, overlap, other central banks, and how the premium depends on the measure.
    equivalent = equivalence(variance)
    short = equivalence(event_variance(expiry_panel(trades[trades.days <= 7])))
    equivalent.assign(sample="All tenors").pipe(lambda a: pd.concat([a, short.assign(sample="Up to 7 days")])).round(3).to_csv(RESULTS / "further_equivalence.csv", index=False)
    print(equivalent[equivalent.pair == "All pairs"][["event_type", "priced_bp2", "gap_bp2", "gap_se", "bound_bp2", "low90", "high90", "half_width_share_of_priced", "verdict"]].round(2).to_string(index=False), flush=True)
    print(short[short.pair == "All pairs"][["event_type", "priced_bp2", "gap_bp2", "gap_se", "bound_bp2", "low90", "high90", "half_width_share_of_priced", "verdict"]].round(2).to_string(index=False), flush=True)
    event_variance(expiry_panel(trades), with_foreign=True).round(4).to_csv(RESULTS / "further_event_variance_foreign.csv", index=False)
    same_day = same_day_effect(units)
    same_day.to_csv(RESULTS / "further_same_day.csv", header=["value"])
    print(same_day.round(3).to_string(), flush=True)
    block = month_block_se(units, f"log_vr ~ has_event + {base}", "has_event", rng)
    pd.Series({"coef": main_fit.params["has_event"], "two_way_se": main_fit.bse["has_event"], "month_block_se": block}).to_csv(RESULTS / "further_overlap_se.csv", header=["value"])
    print("block se", round(block, 4), flush=True)

    all_trades, all_units = pooled_units(options, bars, events, Spec(all_prints=True))
    frequency_gains = {"hourly": gains, "every 15 minutes": hedged_gains(trades, bars, 15), "daily": hedged_gains(trades, bars, 1440)}
    all_gains = {"hourly": hedged_gains(all_trades, bars), "every 15 minutes": hedged_gains(all_trades, bars, 15), "daily": hedged_gains(all_trades, bars, 1440)}
    measures = pd.concat([premium_measures(units, frequency_gains, "Baseline"), premium_measures(all_units, all_gains, "All prints")])
    measures.round(4).to_csv(RESULTS / "further_premium_measures.csv", index=False)
    print(measures.round(3).to_string(index=False), flush=True)

    smile = smile_check(options, bars, events)
    smile.round(3).to_csv(RESULTS / "further_smile.csv", index=False)
    print(smile.round(3).to_string(index=False), flush=True)

    straddle_rows = [straddle_summary(event_straddles(t, events)).assign(prints=label) for t, label in [(trades, "Baseline"), (all_trades, "All prints")]]
    pd.concat(straddle_rows).round(3).to_csv(RESULTS / "further_straddles_by_prints.csv", index=False)

    pooled = variance[variance.pair == "All pairs"]
    claims = [(f"Event premium, {r.event_type}", r.gap_bp2, r.gap_p) for r in pooled.itertuples()]
    claims += [("Hedged gain, event effect", hedged.event_effect_bp.iloc[0], hedged.effect_p.iloc[0]), ("Log variance ratio, event effect", wild.coef.iloc[0], wild.cluster_p.iloc[0])]
    table = pd.DataFrame(claims, columns=["claim", "estimate", "p"])
    table["holm_p"] = multipletests(table.p, method="holm")[1]
    table.round(4).to_csv(RESULTS / "further_verdicts.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
