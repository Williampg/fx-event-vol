"""Checks on the further tests, using simulated data where the right answer is known."""
import numpy as np
import pandas as pd

from src.analysis.further_tests import delta_hedged_gain, equivalence, event_variance, weekday_time, wild_cluster_p
from src.analysis.pricing import gk_price


def test_weekend_does_not_count_as_trading_time():
    """Friday noon to Monday noon is one weekday, not three days."""
    start = pd.Series(pd.to_datetime(["2026-08-07 12:00"], utc=True))
    end = pd.Series(pd.to_datetime(["2026-08-10 12:00"], utc=True))
    assert abs(weekday_time(start, end)[0] - 1.0) < 1e-9


def test_hedged_gain_averages_zero_when_realised_vol_equals_implied():
    """A fairly priced option hedged often should earn about nothing, whichever way spot goes."""
    rng = np.random.default_rng(1)
    vol, t, n = 0.08, 7 / 365, 7 * 24
    steps = np.linspace(t, 0, n + 1)
    premium = gk_price(1.1, 1.1, t, 0.04, 0.02, vol, True)
    gains = []
    for _ in range(3000):
        shocks = rng.normal(size=n) * vol * np.sqrt(t / n)
        path = 1.1 * np.exp(np.concatenate(([0.0], np.cumsum(shocks + (0.04 - 0.02 - vol ** 2 / 2) * t / n))))
        gains.append(delta_hedged_gain(path, steps, 1.1, premium, vol, 0.04, 0.02, True))
    assert abs(np.mean(gains)) < 3 * np.std(gains) / np.sqrt(len(gains))
    assert np.std(gains) < premium * 0.2


def test_hedged_gain_is_positive_when_realised_vol_is_higher():
    """An option bought at low vol and hedged earns money when spot moves more than priced."""
    rng = np.random.default_rng(2)
    t, n = 7 / 365, 7 * 24
    steps = np.linspace(t, 0, n + 1)
    premium = gk_price(1.1, 1.1, t, 0.0, 0.0, 0.05, True)
    gains = []
    for _ in range(500):
        shocks = rng.normal(size=n) * 0.15 * np.sqrt(t / n)
        gains.append(delta_hedged_gain(1.1 * np.exp(np.concatenate(([0.0], np.cumsum(shocks)))), steps, 1.1, premium, 0.05, 0.0, 0.0, True))
    assert np.mean(gains) > 0


def test_event_variance_recovers_a_known_lump():
    """Build implied variance from base variance plus a known lump per CPI, and read the lump back."""
    rng = np.random.default_rng(3)
    rows = []
    for day in range(300):
        base = rng.uniform(0.5, 1.5) * 1e-5
        for days in (1.0, 2.0, 3.0, 4.0, 5.0):
            cpi = int(days >= 3)
            rows.append({"pair": "EURUSD", "day_id": f"d{day}", "trade_date": str((pd.Timestamp("2025-01-01") + pd.Timedelta(days=day)).date()), "expiry_week": f"w{day % 40}", "weekdays": days, "n_CPI": cpi, "n_NFP": 0, "n_FOMC": 0,
                         "implied_var": base * days + cpi * 4e-5, "realised_var": base * days + cpi * 1e-5})
    table = event_variance(pd.DataFrame(rows)).set_index("event_type").loc["CPI"]
    table = table[table.pair == "All pairs"] if isinstance(table, pd.DataFrame) else table
    table = table.iloc[0] if isinstance(table, pd.DataFrame) else table
    assert abs(table.priced_bp2 - 4000) < 300
    assert abs(table.realised_bp2 - 1000) < 300


def simulated_panel(rng, effect=0.0, n=400, weeks=30):
    """Option-like data with shared noise inside each expiry week, and an event flag set by week."""
    week = rng.integers(0, weeks, n)
    d = pd.DataFrame({"expiry_week": week.astype(str), "treat": (rng.random(weeks)[week] < 0.5).astype(float)})
    d["y"] = rng.normal(size=weeks)[week] + rng.normal(size=n) + effect * d.treat
    return d


def test_wild_bootstrap_has_the_right_false_positive_rate():
    """With no true effect, it should reject about 5% of the time across many datasets."""
    rng = np.random.default_rng(4)
    rejected = [wild_cluster_p(simulated_panel(rng), "y", "treat", "1", rng, draws=99) < 0.05 for _ in range(300)]
    assert 0.01 <= np.mean(rejected) <= 0.10


def test_wild_bootstrap_detects_a_large_effect():
    """A true effect much larger than the noise should give a small p-value."""
    rng = np.random.default_rng(5)
    assert wild_cluster_p(simulated_panel(rng, effect=3.0), "y", "treat", "1", rng, draws=299) < 0.05


def test_equivalence_verdicts_follow_the_interval():
    """A tight premium inside the bound is no premium, a wide one is inconclusive, and a large one differs from zero."""
    v = pd.DataFrame({"priced_bp2": [1000.0, 1000.0, 1000.0], "gap_bp2": [10.0, 10.0, 900.0], "gap_se": [50.0, 400.0, 100.0]})
    assert equivalence(v).verdict.tolist() == ["No premium, within the bound", "Inconclusive", "Premium differs from zero"]


def test_no_event_expiries_recover_a_known_lump():
    from src.analysis.later_tests import no_event_expiries

    days = pd.date_range("2025-01-06", periods=40, freq="B").strftime("%Y-%m-%d")
    rows = []
    for i, day in enumerate(days):
        for kind, n in (("CPI", 1), ("NFP", 1), ("FOMC", 1)):
            for weekdays, has in ((2.0, 0), (6.0, n)):
                row = {"day_id": f"{kind}|{day}", "trade_date": day, "expiry_date": day, "expiry_week": f"2025-{i:02d}", "weekdays": weekdays, "implied_var": (weekdays * 4e-5 + has * 2e-5), "realised_var": (weekdays * 4e-5 + has * 1e-5)}
                row.update({f"n_{k}": (has if k == kind else 0) for k in ("CPI", "NFP", "FOMC")})
                rows.append(row)
    table, _ = no_event_expiries(pd.DataFrame(rows))
    assert np.allclose(table.priced_bp2, 2000.0)
    assert np.allclose(table.gap_bp2, 1000.0)
