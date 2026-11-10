"""Checks on option pricing, tape cleaning and the Kalshi dispersion measure."""
import lzma
import math
import struct

import numpy as np
import pandas as pd

from src.analysis.kalshi_test import ladder_iqr
from src.analysis.pricing import gk_price, implied_vol
from src.config import PAIRS
from src.data.build_options import clean, normalise_strike, to_number
from src.data.build_spot import candle_mids, read_candles

EUR, JPY = PAIRS["EURUSD"], PAIRS["USDJPY"]


def test_implied_vol_recovers_the_input_vol():
    """Pricing at a known vol and solving back must return that vol."""
    price = gk_price(1.10, 1.12, 7 / 365, 0.04, 0.02, 0.08, True)
    assert math.isclose(implied_vol(price, 1.10, 1.12, 7 / 365, 0.04, 0.02, True), 0.08, abs_tol=1e-5)


def test_put_call_parity_holds():
    """Calls and puts must satisfy put-call parity."""
    args = (1.10, 1.12, 0.25, 0.04, 0.02, 0.08)
    call, put = gk_price(*args, True), gk_price(*args, False)
    forward_value = 1.10 * math.exp(-0.02 * 0.25) - 1.12 * math.exp(-0.04 * 0.25)
    assert math.isclose(call - put, forward_value, abs_tol=1e-9)


def test_price_no_vol_can_explain_returns_nan():
    """An impossible price gives a blank result, not a wrong vol."""
    assert math.isnan(implied_vol(5.0, 1.10, 1.00, 7 / 365, 0.04, 0.02, True))


def test_capped_notional_is_parsed():
    """A capped notional such as '110,000,000+' is read as a number."""
    assert to_number(pd.Series(["110,000,000+"])).iloc[0] == 110_000_000


def row(**kw):
    """One made-up EUR/USD tape row, with fields that a test can override."""
    base = {"Dissemination Identifier": "1", "Original Dissemination Identifier": None,
            "Action type": "NEWT", "Event type": "TRAD", "Execution Timestamp": "2026-10-30T14:00:00Z",
            "Expiration Date": "2026-11-06", "UPI FISN": "NA/O Van Call EUR USD", "Strike Price": "1.12",
            "Strike price currency/currency pair": "EUR/USD", "Option Premium Amount": "10,000",
            "Option Premium Currency": "USD", "Notional amount-Leg 1": "1,000,000",
            "Notional currency-Leg 1": "EUR", "Notional amount-Leg 2": "1,120,000",
            "Notional currency-Leg 2": "USD", "Call currency": "EUR", "Put currency": "USD",
            "report_date": "2026-10-30"}
    base.update(kw)
    return base


def yen_row(**kw):
    """One made-up USD/JPY tape row, with fields that a test can override."""
    base = row(**{"UPI FISN": "NA/O Van Put JPY USD", "Strike Price": "155", "Strike price currency/currency pair": "USD/JPY",
                  "Notional currency-Leg 1": "USD", "Notional amount-Leg 1": "1,000,000", "Notional currency-Leg 2": "JPY",
                  "Notional amount-Leg 2": "155,000,000", "Call currency": "USD", "Put currency": "JPY"})
    base.update(kw)
    return base


def test_later_error_report_removes_the_trade():
    """A trade later reported as an error must be dropped."""
    df = pd.DataFrame([row(), row(**{"Dissemination Identifier": "2", "Action type": "EROR",
                                     "Original Dissemination Identifier": "1"})])
    assert clean(df, EUR)[0].empty


def test_stale_execution_date_is_dropped():
    """A trade executed long before its report date must be dropped."""
    assert clean(pd.DataFrame([row(**{"Execution Timestamp": "2008-04-22T00:00:00Z"})]), EUR)[0].empty


def test_reciprocal_strike_is_inverted():
    """A strike quoted the other way round is converted to the market convention."""
    df = pd.DataFrame([row(**{"Strike Price": "0.8928571", "Strike price currency/currency pair": "USD/EUR"})])
    assert math.isclose(clean(df, EUR)[0].strike.iloc[0], 1.12, abs_tol=1e-6)


def test_blank_quote_pair_is_inferred_from_the_strike_level():
    """A missing quote convention is worked out from the strike's size."""
    raw = pd.Series([0.00645, 155.0])
    assert normalise_strike(raw, pd.Series([None, None], dtype=object), JPY).round(1).tolist() == [155.0, 155.0]


def test_usd_call_is_a_eur_put():
    """A call on USD counts as a put on EUR."""
    df = pd.DataFrame([row(**{"Call currency": "USD", "Put currency": "EUR"})])
    assert not clean(df, EUR)[0].is_base_call.iloc[0]


def test_put_on_jpy_is_a_usd_call_when_the_call_field_is_blank():
    """With no call field, the product name decides the option's direction."""
    out = clean(pd.DataFrame([yen_row(**{"Call currency": None})]), JPY)[0]
    assert out.is_base_call.iloc[0]
    assert out.notional_base.iloc[0] == 1_000_000


def test_blank_call_field_does_not_count_as_agreeing():
    """A missing call field must not pass the agreement check."""
    assert not clean(pd.DataFrame([row(**{"Call currency": None})]), EUR)[0].call_field_agrees.iloc[0]


def test_ladder_iqr_on_a_known_ladder():
    """A known Kalshi ladder gives the expected dispersion."""
    strikes = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    assert math.isclose(ladder_iqr(strikes, np.array([0.9, 0.75, 0.5, 0.25, 0.1])), 0.2, abs_tol=1e-9)


def test_ladder_iqr_is_blank_when_quartiles_are_not_spanned():
    """A ladder that misses a quartile gives a blank result."""
    assert math.isnan(ladder_iqr(np.array([0.1, 0.2]), np.array([0.6, 0.5])))


def test_candles_give_time_close_and_volume(tmp_path):
    """A known candle record decodes to the right time, close and volume."""
    path = tmp_path / "20260803_BID.bi5"
    path.write_bytes(lzma.compress(struct.pack(">5if", 120, 111000, 111050, 110990, 111060, 2.5)))
    candle = read_candles(str(path)).iloc[0]
    assert candle.timestamp == pd.Timestamp("2026-08-03 00:02", tz="UTC")
    assert candle.close == 111050 and candle.volume == 2.5


def test_mids_drop_flat_bars_from_a_closed_market(tmp_path, monkeypatch):
    """Zero-volume bars must not count as trading, and the JPY scale must be used."""
    folder = tmp_path / "USDJPY"
    folder.mkdir()
    records = [(0, 150000, 150000, 150000, 150000, 3.0), (60, 150000, 150000, 150000, 150000, 0.0)]
    for side, shift in (("BID", 0), ("ASK", 20)):
        body = b"".join(struct.pack(">5if", t, o, c + shift, l, h, v) for t, o, c, l, h, v in records)
        (folder / f"20260803_{side}.bi5").write_bytes(lzma.compress(body))
    monkeypatch.setattr("src.data.build_spot.CANDLES", tmp_path)
    mids = candle_mids("USDJPY")
    assert len(mids) == 1 and abs(mids.mid.iloc[0] - 150.01) < 1e-9
