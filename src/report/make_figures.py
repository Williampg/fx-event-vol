"""Draw the report's charts from results/."""
from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import PAIR_LABELS, PAIRS, REPORT, RESULTS
from src.report import style
from src.report.style import INK, LIGHT, MUTED, NAVY, ORANGE, SERIES, line_kw, panel, zero

FIG = REPORT / "figures"
EVENTS = ["CPI", "NFP", "FOMC"]


def save(fig, name: str) -> None:
    """Tidy the layout, save the chart as a PDF in report/figures/ and free its memory."""
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def save_panels(fig, axes, name: str, ncol: int) -> None:
    """Save a row of panels with one shared legend, taken from the first panel, below them."""
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def term_structure() -> None:
    """Median implied vol by days to expiry for each pair, with and without an event."""
    d = pd.read_csv(RESULTS / "term_structure.csv")
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.9), sharex=True)
    for i, (ax, pair) in enumerate(zip(axes, PAIRS)):
        g = d[d.pair == pair]
        for j, (flag, name) in enumerate([(0, "No event"), (1, "Life contains an event")]):
            h = g[(g.has_event == flag) & (g.units >= 5)]
            ax.plot(h.bucket, h.implied, **line_kw(j), label=name)
        panel(ax, i, PAIR_LABELS[pair])
        ax.set_xlabel("Days to expiry")
    axes[0].set_ylabel("Median implied vol (%)")
    save_panels(fig, axes, "term_structure", 2)


def implied_vs_realised() -> None:
    """Implied against realised vol for each pair, with and without an event."""
    g = pd.read_csv(RESULTS / "groups.csv")
    g = g[g.pair != "All pairs"]
    rows = [(p, grp) for p in PAIRS for grp in ["No event", "Any event"]]
    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    y = np.arange(len(rows))[::-1]
    for yi, (pair, group) in zip(y, rows):
        r = g[(g.pair == pair) & (g.group == group)].iloc[0]
        ax.plot([r.median_iv, r.median_realised_vol], [yi, yi], color=LIGHT, lw=1.0, zorder=1)
        ax.plot(r.median_iv, yi, "o", color=NAVY, ms=5, zorder=2, label="Implied" if yi == y[0] else None)
        ax.plot(r.median_realised_vol, yi, "D", color=ORANGE, mfc="white", mew=0.9, ms=4.5, zorder=2, label="Realised" if yi == y[0] else None)
    ax.set_yticks(y, [f"{PAIR_LABELS[p]}, {g.lower()}" for p, g in rows])
    ax.set_xlabel("Median volatility (%)")
    ax.legend(loc="lower right")
    save(fig, "implied_vs_realised")


def event_profile() -> None:
    """Average absolute five-minute spot move around each kind of release."""
    d = pd.read_csv(RESULTS / "event_profile.csv")
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.9), sharey=True)
    for i, (ax, pair) in enumerate(zip(axes, PAIRS)):
        g = d[d.pair == pair]
        for j, name in enumerate(EVENTS):
            h = g[g.event_type == name]
            colour, ls, _, _ = SERIES[j]
            ax.plot(h.minutes, h.mean_abs_bp, color=colour, ls=ls, lw=1.1, label=name)
        ax.axvline(0, color=INK, lw=0.5, ls="--", zorder=1)
        panel(ax, i, PAIR_LABELS[pair])
        ax.set_xlabel("Minutes from release")
    axes[0].set_ylabel("Mean absolute 5-min move (bp)")
    save_panels(fig, axes, "event_profile", 3)


def interval_plot(ax, coef, se, y) -> None:
    """Point estimates with capped 95% intervals, one per row."""
    ax.errorbar(coef, y, xerr=1.96 * se, fmt="o", color=NAVY, ms=4, elinewidth=0.8, capthick=0.8)
    zero(ax, "x")


def effects() -> None:
    """The event effect and its interval from each regression."""
    d = pd.read_csv(RESULTS / "regressions.csv")
    labels = [("All pairs" if r.model == "Pooled" else (r.term if r.model == "By type" else PAIR_LABELS.get(r.sample, r.sample))) for r in d.itertuples()]
    y = np.arange(len(d))[::-1]
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    interval_plot(ax, d.coef, d.se, y)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Event effect on log realised/implied variance, with 95% interval")
    save(fig, "effects")


def robustness() -> None:
    """The event effect under each alternative assumption."""
    d = pd.read_csv(RESULTS / "robustness.csv").iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.3, 3.3))
    interval_plot(ax, d.event_coef, d.se, np.arange(len(d)))
    ax.set_yticks(np.arange(len(d)), d.spec)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_xlabel("Event effect, with 95% interval")
    save(fig, "robustness")


def straddles() -> None:
    """Each event's option breakeven against the spot move that followed, by pair."""
    s = pd.read_csv(RESULTS / "event_straddles.csv")
    top = max(s.breakeven_bp.max(), s.abs_move_bp.max()) * 1.05
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.95), sharex=True, sharey=True)
    for i, (ax, pair) in enumerate(zip(axes, PAIRS)):
        g = s[s.pair == pair]
        ax.plot([0, top], [0, top], color=INK, lw=0.6, ls="--", zorder=1)
        for j, name in enumerate(EVENTS):
            h = g[g.event_type == name]
            colour, _, marker, filled = SERIES[j]
            ax.scatter(h.breakeven_bp, h.abs_move_bp, s=12, marker=marker, facecolor=colour if filled else "white", edgecolor=colour,
                       lw=0.7, label=name, zorder=3)
        panel(ax, i, PAIR_LABELS[pair])
        ax.set_xlabel("Implied breakeven (bp)")
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_aspect("equal")
    axes[0].set_ylabel("Absolute move to expiry (bp)")
    save_panels(fig, axes, "straddles", 3)


def cumulative_seller() -> None:
    """Running gain from selling event straddles, by pair."""
    s = pd.read_csv(RESULTS / "event_straddles.csv", parse_dates=["event_time"]).sort_values("event_time")
    fig, ax = plt.subplots(figsize=(6.3, 2.7))
    for j, pair in enumerate(PAIRS):
        g = s[s.pair == pair]
        colour, ls, _, _ = SERIES[j]
        ax.step(g.event_time, g.seller_gain_bp.cumsum(), where="post", color=colour, ls=ls, label=PAIR_LABELS[pair])
    zero(ax)
    ax.set_ylabel("Running seller gain (bp of notional)")
    ax.legend(loc="upper left")
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    save(fig, "cumulative_seller")


def fake_dates() -> None:
    """The variance found on fake release calendars, against the variance priced for each real release."""
    draws = pd.read_csv(RESULTS / "later_fake_draws.csv")
    real = pd.read_csv(RESULTS / "later_fake_ranks.csv")
    fig, ax = plt.subplots(figsize=(6.3, 2.5))
    ax.hist(draws.Priced, bins=40, color=LIGHT, edgecolor=INK, lw=0.3, label="Fake calendars")
    lo, _ = ax.get_xlim()
    ax.set_xlim(lo, real.priced_bp2.max() * 1.16)  # room for the right-most label inside the frame
    for r in real.itertuples():
        ax.axvline(r.priced_bp2, color=ORANGE, lw=1.1)
        left = r.release == "NFP"  # NFP and FOMC sit close together, so their labels go on opposite sides
        ax.text(r.priced_bp2, ax.get_ylim()[1] * 0.92, f"{r.release} " if left else f" {r.release}", color=MUTED, ha="right" if left else "left", fontsize=8.5)
    zero(ax, "x")
    ax.set_xlabel("Variance per release, bp squared")
    ax.set_ylabel("Fake calendars")
    save(fig, "fake_dates")


def main() -> None:
    """Delete old figures and draw every figure."""
    FIG.mkdir(parents=True, exist_ok=True)
    style.apply()
    for old in FIG.glob("*.pdf"):
        old.unlink()
    for draw in (term_structure, implied_vs_realised, event_profile, effects, robustness, straddles, cumulative_seller, fake_dates):
        draw()


if __name__ == "__main__":
    main()
