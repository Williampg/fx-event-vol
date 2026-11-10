"""Are FX options that span CPI, NFP or an FOMC decision overpriced?

For each option trade we compare the variance implied by its premium with the variance
spot realised between the trade and expiry. The ratio of realised to implied variance is
below 1 when the option was expensive after the fact. The test compares options whose
life contains an event with same-tenor options whose life does not.

    python -m src.analysis.event_study
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from src.analysis.pricing import implied_vol
from src.config import PAIRS, PROCESSED, RAW, REFERENCE, RESULTS, Pair

EVENT_TYPES = ["CPI", "NFP", "FOMC"]
PROFILE_MINUTES = range(-60, 125, 5)


@dataclass(frozen=True)
class Spec:
    """The choices that define one version of the test. The robustness checks vary these one at a time."""
    name: str = "Baseline"
    expiry_hour_ny: int = 10
    max_moneyness: float = 0.5
    min_days: float = 0.5
    max_days: float = 14.0
    min_notional: float = 0.0
    drop_capped: bool = False
    min_coverage: float = 0.0
    bar_minutes: int = 5
    agreeing_call_field: bool = False
    all_prints: bool = False  # keep package legs and prime brokerage trades, which the baseline drops
    jpy_tokyo_cut: bool = False  # Tokyo cut for USD/JPY only, New York for the others
    drop_cut_ambiguous: bool = False  # drop options with a release between the Tokyo and New York cuts on expiry day
    drop_delayed_events: bool = False  # treat the three shutdown-delayed releases as if absent
    clean_control: bool = False  # drop no-event options whose life holds a decision by the other currency's central bank


def load_rate(ccy: str) -> pd.Series:
    """Read one currency's overnight or policy rate as a decimal, by date."""
    df = pd.read_csv(RAW / f"rate_{ccy}.csv", parse_dates=["date"])
    return df.set_index("date")["rate"].div(100).sort_index()


def load_options(pair: Pair) -> pd.DataFrame:
    """Read one pair's cleaned option trades."""
    options = pd.read_parquet(PROCESSED / f"options_{pair.name}.parquet")
    options["executed"] = pd.to_datetime(options.executed, utc=True)
    return options


def build_realised(bars: pd.DataFrame, minutes: int) -> tuple[pd.Series, pd.Series]:
    """Returns the mid series and cumulative realised variance on the same index.

    A return across a data gap still counts, so a gap makes realised variance noisier
    rather than systematically lower.
    """
    # Each bar is stamped with its closing time, so looking up a time never sees later prices.
    mid = bars.set_index("timestamp")["mid"].resample(f"{minutes}min", label="right", closed="left").last().dropna()
    cum_rv = np.log(mid).diff().pow(2).fillna(0).cumsum()
    return mid, cum_rv


def add_coverage(df: pd.DataFrame, mid: pd.Series, minutes: int) -> pd.DataFrame:
    """Share of expected weekday bars actually present between the trade and expiry."""
    present = pd.Series(np.arange(len(mid)), index=mid.index)
    n_bars = present.reindex(df.end_bar).values - present.reindex(df.start_bar).values
    start = df.executed.dt.tz_localize(None).values.astype("datetime64[D]")
    end = df.expiry.dt.tz_localize(None).values.astype("datetime64[D]")
    weekdays = np.maximum(np.busday_count(start, end), 0.5)
    return df.assign(coverage=np.minimum(n_bars / (weekdays * 1440 / minutes), 1.0))


def expiry_cut(dates: pd.Series, hour_ny: int) -> pd.Series:
    """Convert expiry dates to a UTC time, assuming a cut at the given New York hour."""
    local = (dates + pd.Timedelta(hours=hour_ny)).dt.tz_localize("America/New_York")
    return local.dt.tz_convert("UTC")


def price_trades(options: pd.DataFrame, pair: Pair, mid: pd.Series, cum_rv: pd.Series, spec: Spec, minute_mid: pd.Series) -> pd.DataFrame:
    """Attach spot and rates to each trade, solve its implied vol and measure realised variance over its life."""
    df = options.copy()
    if not spec.all_prints:
        df = df[~(df.is_package | df.is_prime_brokerage)]
    hour_ny = 1 if spec.jpy_tokyo_cut and pair.name == "USDJPY" else spec.expiry_hour_ny
    df["expiry"] = expiry_cut(df.expiry_date, hour_ny)
    df["days"] = (df.expiry - df.executed).dt.total_seconds() / 86400
    df = df[df.days.between(spec.min_days, spec.max_days) & (df.notional_base >= spec.min_notional)]
    if spec.drop_capped:
        df = df[~df.capped]
    if spec.agreeing_call_field:
        df = df[df.call_field_agrees]
    df = df[(df.executed >= mid.index[0]) & (df.expiry <= mid.index[-1])].sort_values("executed").copy()

    # Spot must be observed within 10 minutes of both the trade and the expiry.
    tolerance = pd.Timedelta(minutes=10)
    bars = mid.rename("spot").reset_index()
    start = pd.merge_asof(df[["executed"]], bars, left_on="executed", right_on="timestamp", tolerance=tolerance)
    df["start_bar"] = start.timestamp.array
    # Spot at the trade comes from the one-minute bar that closed just before it. A stale spot
    # matters at short tenors, where a few basis points are a large share of the premium.
    minute = pd.Series(minute_mid.values, index=minute_mid.index + pd.Timedelta(minutes=1)).rename("spot").rename_axis("timestamp").reset_index()
    df["spot"] = pd.merge_asof(df[["executed"]], minute, left_on="executed", right_on="timestamp", tolerance=tolerance).spot.values
    end = pd.merge_asof(df[["expiry"]].reset_index().sort_values("expiry"), bars, left_on="expiry",
                        right_on="timestamp", tolerance=tolerance).set_index("index")
    df["spot_end"], df["end_bar"] = end.spot, end.timestamp
    df = df.dropna(subset=["spot", "spot_end"]).copy()

    trade_day = df.executed.dt.tz_localize(None).dt.normalize()
    df["r_quote"] = load_rate(pair.quote).reindex(trade_day, method="ffill").values
    df["r_base"] = load_rate(pair.base).reindex(trade_day, method="ffill").values
    df["t"] = df.days / 365
    # A premium paid in base currency is converted to quote currency at spot.
    df["unit_price"] = np.where(df.premium_ccy == pair.quote, df.premium, df.premium * df.spot) / df.notional_base
    df["iv"] = [implied_vol(p, s, k, t, rq, rb, c) for p, s, k, t, rq, rb, c in
                zip(df.unit_price, df.spot, df.strike, df.t, df.r_quote, df.r_base, df.is_base_call)]
    df = df[df.iv.between(0.01, 0.40)].copy()
    forward = df.spot * np.exp((df.r_quote - df.r_base) * df.t)
    df["implied_var"] = df.iv ** 2 * df.t
    df["moneyness"] = np.log(df.strike / forward) / np.sqrt(df.implied_var)
    df = df[df.moneyness.abs() <= spec.max_moneyness].copy()
    df["realised_var"] = cum_rv.reindex(df.end_bar).values - cum_rv.reindex(df.start_bar).values
    df["log_return"] = np.log(df.spot_end / df.spot)
    df = add_coverage(df, mid, spec.bar_minutes)
    return df[df.coverage >= spec.min_coverage]


def load_foreign_decisions() -> pd.DataFrame:
    """Decisions by the ECB, Bank of England and Bank of Japan, as UTC times by pair."""
    d = pd.read_csv(REFERENCE / "foreign_central_banks.csv")
    d["event_time"] = pd.to_datetime(d.date + " " + d.time_utc, utc=True)
    return d


def tag_events(df: pd.DataFrame, events: pd.DataFrame, foreign: pd.Series | None = None) -> pd.DataFrame:
    """Count the US releases between each trade and its expiry, by type, and the foreign decisions if given."""
    df = df.copy()
    start, end = df.executed.values, df.expiry.values
    decisions = np.sort(foreign.values) if foreign is not None else np.array([], dtype="datetime64[ns]")
    df["n_foreign"] = np.searchsorted(decisions, end) - np.searchsorted(decisions, start)
    subsets = [("n_events", events.event_time.values)] + \
        [(f"n_{t}", events.loc[events.event_type == t, "event_time"].values) for t in EVENT_TYPES]
    for label, times in subsets:
        times = np.sort(times)
        df[label] = np.searchsorted(times, end) - np.searchsorted(times, start)
    df["has_event"] = (df.n_events > 0).astype(int)
    return df


def to_units(df: pd.DataFrame) -> pd.DataFrame:
    """One row per pair, trade date and expiry, using medians so one package counts once."""
    df = df.assign(trade_date=df.executed.dt.date.astype(str), expiry_week=df.expiry_date.dt.strftime("%G-%V"))
    units = df.groupby(["pair", "trade_date", "expiry_date"], as_index=False).agg(
        prints=("id", "size"), iv=("iv", "median"), implied_var=("implied_var", "median"),
        realised_var=("realised_var", "median"), days=("days", "median"), log_return=("log_return", "median"),
        n_events=("n_events", "max"), n_CPI=("n_CPI", "max"), n_NFP=("n_NFP", "max"), n_FOMC=("n_FOMC", "max"),
        n_foreign=("n_foreign", "max"), has_event=("has_event", "max"), expiry_week=("expiry_week", "first"), coverage=("coverage", "median"))
    units = units[units.realised_var > 0].copy()
    units["variance_ratio"] = units.realised_var / units.implied_var
    units["log_vr"] = np.log(units.variance_ratio)
    units["realised_vol"] = np.sqrt(units.realised_var / (units.days / 365))
    units["vol_gap"] = (units.iv - units.realised_vol) * 100
    units["squared_ratio"] = units.log_return ** 2 / units.implied_var
    return units


def cluster_fit(formula: str, data: pd.DataFrame):
    """OLS with standard errors clustered two ways, by expiry week and by trade week.

    Options expiring in one week share a spot path, and so do options traded in one week.
    A 14-day option spans two expiry weeks, so clustering on expiry week alone is too small.
    """
    fit_data = data.reset_index(drop=True)
    trade_week = pd.to_datetime(fit_data.trade_date).dt.strftime("%G-%V").astype("category").cat.codes.values
    expiry_week = fit_data.expiry_week.astype("category").cat.codes.values
    model = smf.ols(formula, data=fit_data)
    two_way = model.fit(cov_type="cluster", cov_kwds={"groups": np.column_stack([expiry_week, trade_week])})
    # Two-way variances can come out negative in small groups, and then one way is the safe fallback.
    return two_way if (np.diag(two_way.cov_params()) > 0).all() else model.fit(cov_type="cluster", cov_kwds={"groups": expiry_week})


def pooled_units(options, bars, events, spec: Spec) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Price every pair's trades and return them both as single trades and as one-per-group units."""
    if spec.drop_delayed_events:
        events = events[~events.anomalous.astype(bool)]
    decisions = load_foreign_decisions()
    trades, units = [], []
    for pair in PAIRS.values():
        mid, cum_rv = build_realised(bars[pair.name], spec.bar_minutes)
        minute_mid = bars[pair.name].set_index("timestamp")["mid"].sort_index()
        foreign = decisions.loc[decisions.pair == pair.name, "event_time"]
        priced = tag_events(price_trades(options[pair.name], pair, mid, cum_rv, spec, minute_mid), events, foreign)
        if spec.drop_cut_ambiguous:
            priced = priced[~cut_ambiguous(priced, events)]
        if spec.clean_control:
            priced = priced[(priced.n_events > 0) | (priced.n_foreign == 0)]
        trades.append(priced)
        units.append(to_units(priced))
    return pd.concat(trades, ignore_index=True), pd.concat(units, ignore_index=True)


def cut_ambiguous(df: pd.DataFrame, events: pd.DataFrame) -> pd.Series:
    """True when a release on the expiry date falls between the Tokyo and New York cuts, so its inclusion depends on the cut."""
    tokyo, new_york = expiry_cut(df.expiry_date, 1), expiry_cut(df.expiry_date, 10)
    times = np.sort(events.event_time.values)
    return pd.Series(np.searchsorted(times, new_york.values) > np.searchsorted(times, tokyo.values), index=df.index)


def group_table(units: pd.DataFrame) -> pd.DataFrame:
    """Implied vol, realised vol and their gap for each event group, pooled and by pair."""
    def masks(u):
        """Select each event group within a set of units."""
        return {"No event": u.n_events == 0, "Any event": u.n_events > 0,
                "CPI only": (u.n_CPI > 0) & (u.n_events == u.n_CPI),
                "NFP only": (u.n_NFP > 0) & (u.n_events == u.n_NFP),
                "FOMC only": (u.n_FOMC > 0) & (u.n_events == u.n_FOMC),
                "Two or more": u.n_events >= 2}
    rows = []
    for pair, u in [("All pairs", units)] + list(units.groupby("pair")):
        for name, mask in masks(u).items():
            g = u[mask]
            fit = cluster_fit("vol_gap ~ 1", g)
            mean_vr = cluster_fit("variance_ratio ~ 1", g)
            rows.append({"pair": pair, "group": name, "units": len(g), "median_days": g.days.median(),
                         "median_iv": g.iv.median() * 100, "median_realised_vol": g.realised_vol.median() * 100,
                         "median_vr": g.variance_ratio.median(), "mean_vr": mean_vr.params.iloc[0], "mean_vr_se": mean_vr.bse.iloc[0],
                         "mean_vol_gap": fit.params.iloc[0], "gap_se": fit.bse.iloc[0]})
    return pd.DataFrame(rows)


def regressions(units: pd.DataFrame) -> pd.DataFrame:
    """Estimate the event effect pooled, by release type, by pair and by tenor."""
    rows = []

    def add(model: str, sample: str, formula: str, data: pd.DataFrame, terms: dict[str, str]) -> None:
        """Run one regression and add the chosen terms to the table."""
        fit = cluster_fit(formula, data)
        for term, label in terms.items():
            rows.append({"model": model, "sample": sample, "term": label, "coef": fit.params[term], "se": fit.bse[term],
                         "p": fit.pvalues[term], "units": int(fit.nobs), "clusters": data.expiry_week.nunique()})

    base = "log_vr ~ has_event + np.log(days)"
    add("Pooled", "All pairs, all tenors", base + " + C(pair)", units, {"has_event": "Any event"})
    add("By type", "All pairs, all tenors", "log_vr ~ I(n_CPI > 0) + I(n_NFP > 0) + I(n_FOMC > 0) + np.log(days) + C(pair)", units,
        {"I(n_CPI > 0)[T.True]": "CPI", "I(n_NFP > 0)[T.True]": "NFP", "I(n_FOMC > 0)[T.True]": "FOMC"})
    for pair, g in units.groupby("pair"):
        add("By pair", pair, base, g, {"has_event": "Any event"})
    for lo, hi, label in [(0, 3, "Up to 3 days"), (3, 7, "3-7 days"), (7, 14.01, "7-14 days")]:
        sub = units[(units.days > lo) & (units.days <= hi)]
        add("By tenor", label, base + " + C(pair)", sub, {"has_event": "Any event"})
    return pd.DataFrame(rows)


def event_straddles(trades: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """For each pair and event, the shortest option traded in the prior 24 hours and expiring after it."""
    rows = []
    for pair, df in trades.groupby("pair"):
        for _, ev in events.iterrows():
            t0 = ev.event_time
            near = df[(df.executed < t0) & (df.executed >= t0 - pd.Timedelta(hours=24)) & (df.expiry > t0) & (df.days <= 4)]
            if near.empty:
                continue
            g = near[near.expiry == near.expiry.min()]
            rows.append({"pair": pair, "event_id": ev.event_id, "event_type": ev.event_type, "event_time": t0,
                         "prints": len(g), "days": g.days.median(), "iv": g.iv.median() * 100,
                         "breakeven_bp": math.sqrt(2 / math.pi) * math.sqrt(g.implied_var.median()) * 1e4,
                         "abs_move_bp": abs(g.log_return.median()) * 1e4})
    out = pd.DataFrame(rows)
    out["seller_gain_bp"] = out.breakeven_bp - out.abs_move_bp
    return out


def straddle_summary(s: pd.DataFrame) -> pd.DataFrame:
    """Average seller gain overall, by pair and by release type, with errors clustered by event."""
    rows = []
    for label, g in [("All", s)] + [(k, v) for k, v in s.groupby("pair")] + [(k, v) for k, v in s.groupby("event_type")]:
        # Pairs react to the same release, so standard errors cluster by event.
        fit = smf.ols("seller_gain_bp ~ 1", data=g).fit(
            cov_type="cluster", cov_kwds={"groups": g.event_id.astype("category").cat.codes})
        rows.append({"group": label, "n": len(g), "events": g.event_id.nunique(), "breakeven_bp": g.breakeven_bp.mean(),
                     "abs_move_bp": g.abs_move_bp.mean(), "seller_gain_bp": fit.params.iloc[0], "se": fit.bse.iloc[0],
                     "t": fit.tvalues.iloc[0], "seller_win_rate": (g.seller_gain_bp > 0).mean()})
    return pd.DataFrame(rows)


def event_profile(bars: dict[str, pd.DataFrame], events: pd.DataFrame) -> pd.DataFrame:
    """Average absolute 5-minute spot move around each kind of release, in basis points."""
    rows = []
    for pair, b in bars.items():
        ret = np.log(b.set_index("timestamp")["mid"].resample("5min").last()).diff().abs() * 1e4
        for kind, g in events.groupby("event_type"):
            for m in PROFILE_MINUTES:
                # A bar ending m+5 minutes after the event holds the return from m to m+5.
                moves = ret.reindex(g.event_time + pd.Timedelta(minutes=m + 5))
                rows.append({"pair": pair, "event_type": kind, "minutes": m, "mean_abs_bp": moves.mean()})
    return pd.DataFrame(rows)


def term_structure(units: pd.DataFrame) -> pd.DataFrame:
    """Median implied and realised vol by days to expiry, with and without an event."""
    edges = [0, 2, 4, 6, 8, 10, 12, 14.01]
    u = units.assign(bucket=pd.cut(units.days, edges, labels=[1, 3, 5, 7, 9, 11, 13]).astype(int))
    return u.groupby(["pair", "bucket", "has_event"], as_index=False).agg(
        implied=("iv", lambda x: x.median() * 100), realised=("realised_vol", lambda x: x.median() * 100), units=("iv", "size"))


def main() -> None:
    """Load everything, run the main test, the robustness checks and the straddles, and save the results."""
    RESULTS.mkdir(exist_ok=True)
    options = {name: load_options(p) for name, p in PAIRS.items()}
    bars = {name: pd.read_parquet(PROCESSED / f"spot_{name}.parquet") for name in PAIRS}
    start = pd.Timestamp("2024-11-01", tz="UTC")
    last_bar = min(b.timestamp.max() for b in bars.values())
    events = pd.read_csv(REFERENCE / "events.csv")
    events["event_time"] = pd.to_datetime(events.event_time, utc=True)
    events = events[(events.event_time >= start) & (events.event_time <= last_bar)].reset_index(drop=True)
    options = {k: v[v.executed >= start] for k, v in options.items()}

    base = Spec()
    trades, units = pooled_units(options, bars, events, base)
    units.to_csv(RESULTS / "units.csv", index=False)
    summary = trades.groupby("pair").size().rename("near_money_trades").to_frame().join(
        units.groupby("pair").size().rename("units"))
    summary.loc["All"] = summary.sum()
    summary.to_csv(RESULTS / "sample_sizes.csv")
    print(summary.to_string(), "| events", events.event_type.value_counts().to_dict(), "| sample", units.trade_date.min(), units.trade_date.max())

    for name, frame in [("groups", group_table(units)), ("regressions", regressions(units)),
                        ("term_structure", term_structure(units)), ("event_profile", event_profile(bars, events))]:
        frame.round(4).to_csv(RESULTS / f"{name}.csv", index=False)
        if name in ("groups", "regressions"):
            print(frame.round(3).to_string(index=False), "\n")

    specs = [base, Spec("All prints, with packages and prime brokerage", all_prints=True), Spec("Foreign decisions removed from the control group", clean_control=True),
             Spec("Tokyo cut for all pairs (about 1am New York)", expiry_hour_ny=1), Spec("Tokyo cut for USD/JPY only", jpy_tokyo_cut=True),
             Spec("Dropping options whose event depends on the cut", drop_cut_ambiguous=True), Spec("Dropping the three delayed releases", drop_delayed_events=True),
             Spec("At the money only (0.25)", max_moneyness=0.25),
             Spec("Wider moneyness (1.0)", max_moneyness=1.0), Spec("Notional of at least 5m base", min_notional=5e6),
             Spec("Drop capped notionals", drop_capped=True), Spec("Up to 7 days", max_days=7), Spec("At least 1 day", min_days=1),
             Spec("30-minute bars", bar_minutes=30), Spec("Data coverage of at least 90%", min_coverage=0.90),
             Spec("Call field agrees with name", agreeing_call_field=True)]
    rows = []
    for spec in specs:
        _, u = pooled_units(options, bars, events, spec)
        fit = cluster_fit("log_vr ~ has_event + np.log(days) + C(pair)", u)
        rows.append({"spec": spec.name, "units": len(u), "with_event": int(u.has_event.sum()), "event_coef": fit.params["has_event"],
                     "se": fit.bse["has_event"], "p": fit.pvalues["has_event"]})
    robust = pd.DataFrame(rows)
    robust.round(4).to_csv(RESULTS / "robustness.csv", index=False)
    print(robust.round(3).to_string(index=False), "\n")

    straddles = event_straddles(trades, events)
    straddles.round(3).to_csv(RESULTS / "event_straddles.csv", index=False)
    s = straddle_summary(straddles)
    s.round(3).to_csv(RESULTS / "event_straddle_summary.csv", index=False)
    print(s.round(2).to_string(index=False), "\n")

    coverage = units.groupby("has_event").coverage.mean()
    fit = cluster_fit("squared_ratio ~ has_event + np.log(days) + C(pair)", units)
    grid = pd.DataFrame([{"mean_ratio_no_event": units.loc[units.has_event == 0, "squared_ratio"].mean(),
                          "mean_ratio_event": units.loc[units.has_event == 1, "squared_ratio"].mean(),
                          "event_coef": fit.params["has_event"], "se": fit.bse["has_event"], "p": fit.pvalues["has_event"],
                          "coverage_no_event": coverage[0], "coverage_event": coverage[1]}])
    grid.round(3).to_csv(RESULTS / "grid_free_test.csv", index=False)
    print(grid.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
