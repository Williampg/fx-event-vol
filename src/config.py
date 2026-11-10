"""Paths and the currency pairs studied."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
REFERENCE = ROOT / "reference"
REPORT = ROOT / "report"


@dataclass(frozen=True)
class Pair:
    """base/quote spot convention. `fisn` is how the tape's product name orders the pair."""
    name: str
    base: str
    quote: str
    fisn: str
    strike_low: float
    strike_high: float


PAIRS = {
    "EURUSD": Pair("EURUSD", "EUR", "USD", "EUR USD", 0.80, 1.60),
    "USDJPY": Pair("USDJPY", "USD", "JPY", "JPY USD", 100.0, 200.0),
    "GBPUSD": Pair("GBPUSD", "GBP", "USD", "GBP USD", 1.00, 1.80),
}
PAIR_LABELS = {"EURUSD": "EUR/USD", "USDJPY": "USD/JPY", "GBPUSD": "GBP/USD"}
