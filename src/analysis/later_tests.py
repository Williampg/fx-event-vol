"""Tests added on 4 November 2026 after a literature check, set out in reference/test_plan.md.

Zhong (2026) warns that a flexible no-event surface fitted to quotes spanning an event can absorb
the event premium. So I ask whether the per-release regression finds lumps on fake dates, and read
the lump again using only expiries that contain no release. All of this is exploratory.

    python -m src.analysis.later_tests
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.event_study import Spec, cluster_fit, pooled_units
from src.analysis.further_tests import EVENT_TYPES, expiry_panel
from src.analysis.straddle_checks import load_inputs
from src.config import REFERENCE, RESULTS

SEED = 20261104
DRAWS = 999
STRETCH_LIMITS = [2, 3, 5]  # weekdays beyond the base expiries, chosen after seeing the first result
MIN_UNITS = 20
OUTCOMES = {"Priced": "iv_per_day", "Realised": "rv_per_day", "Gap": "gap_per_day"}


def prepared(u: pd.DataFrame) -> pd.DataFrame:
    """Per-weekday variance and release terms, with each pair-day's mean removed, as in the main regression."""
    d = u.assign(iv_per_day=u.implied_var / u.weekdays * 1e8, rv_per_day=u.realised_var / u.weekdays * 1e8, log_t=np.log(u.weekdays))
    d["gap_per_day"] = d.iv_per_day - d.rv_per_day
    for kind in EVENT_TYPES:
        d[f"x_{kind}"] = d[f"n_{kind}"] / d.weekdays
    cols = list(OUTCOMES.values()) + [f"x_{k}" for k in EVENT_TYPES] + ["log_t"]
    d[cols] = d[cols] - d.groupby("day_id")[cols].transform("mean")
    d["trade_week"] = pd.to_datetime(d.trade_date).dt.strftime("%G-%V")
    return d.reset_index(drop=True)


def two_way_se(x: np.ndarray, resid: np.ndarray, groups: tuple[np.ndarray, np.ndarray, np.ndarray]) -> float:
    """Two-way clustered standard error for one coefficient after the other terms are partialled out."""
    score = x * resid
    total = sum(sign * (np.bincount(g, score) ** 2).sum() for g, sign in zip(groups, (1, 1, -1)))
    return float(np.sqrt(max(total, 0.0)) / (x @ x))


def fake_dates(d: pd.DataFrame, events: pd.DataFrame, foreign: pd.Series, draws: int = DRAWS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add a lump on randomly chosen release-free weekdays, many times, and see what the regression finds."""
    real_days = events.event_time.dt.normalize().dt.tz_localize(None).unique()
    span = pd.bdate_range(d.trade_date.min(), d.expiry_date.max())
    free = span[~span.isin(real_days) & ~span.isin(pd.to_datetime(foreign))]
    n_dates = len(real_days)
    start = np.searchsorted(free, pd.to_datetime(d.trade_date).values, side="right")
    end = np.searchsorted(free, pd.to_datetime(d.expiry_date).values, side="right")
    weekdays = d.weekdays_raw.to_numpy()
    day_codes = d.day_id.astype("category").cat.codes.to_numpy()
    n_days = day_codes.max() + 1
    counts = np.bincount(day_codes, minlength=n_days)
    expiry, trade = d.expiry_week.astype("category").cat.codes.to_numpy(), d.trade_week.astype("category").cat.codes.to_numpy()
    both = pd.factorize(expiry.astype(str) + "|" + trade.astype(str))[0]
    groups = (expiry, trade, both)
    base = d[[f"x_{k}" for k in EVENT_TYPES] + ["log_t"]].to_numpy()
    q, _ = np.linalg.qr(base)
    ys = {name: d[col].to_numpy() - q @ (q.T @ d[col].to_numpy()) for name, col in OUTCOMES.items()}
    rng = np.random.default_rng(SEED)
    rows = []
    for draw in range(draws):
        chosen = np.zeros(len(free) + 1)
        chosen[1:][rng.choice(len(free), n_dates, replace=False)] = 1
        total = np.cumsum(chosen)
        fake = (total[end] - total[start]) / weekdays
        fake = fake - (np.bincount(day_codes, fake, minlength=n_days) / counts)[day_codes]
        fake = fake - q @ (q.T @ fake)
        row = {"draw": draw}
        for name, y in ys.items():
            beta = float(fake @ y / (fake @ fake))
            row[name] = beta
            row[f"{name}_t"] = beta / two_way_se(fake, y - beta * fake, groups)
        rows.append(row)
    draws_frame = pd.DataFrame(rows)
    real = {k: cluster_fit(f"iv_per_day ~ x_{'+x_'.join(EVENT_TYPES)} + log_t - 1", d).params[f"x_{k}"] for k in EVENT_TYPES}
    summary = []
    for name in OUTCOMES:
        s = draws_frame[name]
        summary.append({"outcome": name, "mean_fake_bp2": s.mean(), "sd_fake_bp2": s.std(), "p05": s.quantile(0.05), "p95": s.quantile(0.95), "reject_5pct": (draws_frame[f"{name}_t"].abs() > 1.96).mean(), "free_days": len(free), "fake_dates": n_dates})
    priced = draws_frame["Priced"]
    ranks = pd.DataFrame([{"release": k, "priced_bp2": v, "above_share_of_fake": (priced < v).mean(), "largest_fake": priced.max()} for k, v in real.items()])
    draws_frame[["draw", "Priced"]].round(2).to_csv(RESULTS / "later_fake_draws.csv", index=False)
    return pd.DataFrame(summary), ranks


def no_event_expiries(u: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read each lump using a base rate taken only from expiries on the same pair and day that contain no release.

    The base expiries are short, so the second table limits how many weekdays the base rate is stretched over.
    """
    d = u.assign(n_any=u[[f"n_{k}" for k in EVENT_TYPES]].sum(axis=1))
    quiet = d[d.n_any == 0].assign(iv_rate=lambda x: x.implied_var / x.weekdays, rv_rate=lambda x: x.realised_var / x.weekdays)
    rates = quiet.groupby("day_id").agg(iv_rate=("iv_rate", "mean"), rv_rate=("rv_rate", "mean"), base_weekdays=("weekdays", "mean"))
    one = d[d.n_any == 1].join(rates, on="day_id", how="inner")
    one["priced"] = (one.implied_var - one.iv_rate * one.weekdays) * 1e8
    one["realised"] = (one.realised_var - one.rv_rate * one.weekdays) * 1e8
    one["gap"] = one.priced - one.realised
    one["stretch"] = one.weekdays - one.base_weekdays
    rows, limits = [], []
    for kind in EVENT_TYPES:
        part = one[one[f"n_{kind}"] == 1]
        fits = {y: cluster_fit(f"{y} ~ 1", part) for y in ("priced", "realised", "gap")}
        rows.append({"release": kind, "priced_bp2": fits["priced"].params.iloc[0], "priced_se": fits["priced"].bse.iloc[0], "priced_move_bp": np.sqrt(max(fits["priced"].params.iloc[0], 0)),
                     "realised_bp2": fits["realised"].params.iloc[0], "realised_se": fits["realised"].bse.iloc[0], "gap_bp2": fits["gap"].params.iloc[0], "gap_se": fits["gap"].bse.iloc[0], "gap_p": fits["gap"].pvalues.iloc[0],
                     "median_priced": part.priced.median(), "median_realised": part.realised.median(), "median_gap": part.gap.median(), "median_weekdays": part.weekdays.median(), "median_base_weekdays": part.base_weekdays.median(),
                     "units": len(part), "pair_days": part.day_id.nunique()})
        for limit in STRETCH_LIMITS:
            near = part[part.stretch.abs() <= limit]
            if len(near) >= MIN_UNITS:
                gap = cluster_fit("gap ~ 1", near)
                limits.append({"release": kind, "max_stretch": limit, "units": len(near), "priced_bp2": near.priced.mean(), "realised_bp2": near.realised.mean(), "gap_bp2": gap.params.iloc[0], "gap_se": gap.bse.iloc[0], "gap_p": gap.pvalues.iloc[0]})
    return pd.DataFrame(rows), pd.DataFrame(limits)


def main() -> None:
    """Run the later tests and save every table."""
    options, bars, events = load_inputs()
    trades, units = pooled_units(options, bars, events, Spec())
    u = expiry_panel(trades)
    d = prepared(u).assign(weekdays_raw=u.reset_index(drop=True).weekdays)
    foreign = pd.read_csv(REFERENCE / "foreign_central_banks.csv").iloc[:, 0]
    summary, ranks = fake_dates(d, events, foreign)
    separate, limits = no_event_expiries(u)
    for name, frame in [("fake_dates", summary), ("fake_ranks", ranks), ("no_event_expiries", separate), ("no_event_limits", limits)]:
        frame.round(4).to_csv(RESULTS / f"later_{name}.csv", index=False)
        print(f"\n{name.upper()}\n", frame.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
