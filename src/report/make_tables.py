"""Write each report table as LaTeX rows from results/, so no number is retyped by hand."""
from __future__ import annotations

import pandas as pd

from src.config import PAIR_LABELS, REPORT, RESULTS

TAB = REPORT / "tables"
FUNNEL = {"vanilla_rows": "Vanilla option rows", "new_trades": "New trades",
          "after_error_removal": "After removing duplicates and reported errors",
          "executed_near_report_date": "Executed within 3 days of the report date",
          "has_strike_premium_notional": "Usable strike, premium and notional", "strike_in_range": "Strike in a sensible range",
          "not_package_or_prime_brokerage": "Not a package leg or prime brokerage trade"}
EVENT_ORDER = ["CPI", "NFP", "FOMC"]


def write_rows(name: str, rows: list[str]) -> None:
    """Save table rows as a .tex file in report/tables/."""
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / f"{name}.tex").write_text("\n".join(rows) + "\n")


def p_text(p: float) -> str:
    """Format a p-value, showing small ones as <0.01."""
    return "$<$0.01" if p < 0.01 else f"{p:.2f}"


def label(name: str) -> str:
    """Show a pair code in its usual form, such as EUR/USD."""
    return PAIR_LABELS.get(name, name)


def main() -> None:
    """Turn each results CSV into LaTeX table rows, so no number is typed by hand."""
    c = pd.read_csv(RESULTS / "option_filter_counts.csv")
    write_rows("funnel", [f"{FUNNEL[r.step]} & {r.EURUSD:,.0f} & {r.USDJPY:,.0f} & {r.GBPUSD:,.0f} \\\\" for r in c.itertuples()])
    g = pd.read_csv(RESULTS / "groups.csv")
    write_rows("groups", [
        f"{r.group} & {r.units:,.0f} & {r.median_days:.1f} & {r.median_iv:.2f} & {r.median_realised_vol:.2f} & {r.median_vr:.2f} & {r.mean_vr:.2f} ({r.mean_vr_se:.2f}) & {r.mean_vol_gap:.2f} ({r.gap_se:.2f}) \\\\"
        for r in g[g.pair == "All pairs"].itertuples()])
    write_rows("groups_pair", [
        f"{label(r.pair)} & {r.group} & {r.units:,.0f} & {r.median_iv:.2f} & {r.median_realised_vol:.2f} & {r.median_vr:.2f} & {r.mean_vr:.2f} ({r.mean_vr_se:.2f}) & {r.mean_vol_gap:.2f} ({r.gap_se:.2f}) \\\\"
        for r in g[(g.pair != "All pairs") & g.group.isin(["No event", "Any event"])].itertuples()])
    reg = pd.read_csv(RESULTS / "regressions.csv")
    write_rows("regressions", [
        f"{r.term} & {label(r.sample).replace('-', '--') if r.sample[0].isdigit() else label(r.sample)} & {r.coef:.3f} & {r.se:.3f} & {p_text(r.p)} & {r.units:,.0f} \\\\"
        for r in reg.itertuples()])
    rb = pd.read_csv(RESULTS / "robustness.csv")
    write_rows("robustness", [
        f"{r.spec.replace('%', chr(92) + '%')} & {r.units:,.0f} & {r.with_event:,.0f} & {r.event_coef:.3f} & {r.se:.3f} & {p_text(r.p)} \\\\" for r in rb.itertuples()])
    s = pd.read_csv(RESULTS / "event_straddle_summary.csv")
    write_rows("straddles", [
        f"{label(r.group)} & {r.n:.0f} & {r.events:.0f} & {r.breakeven_bp:.1f} & {r.abs_move_bp:.1f} & {r.seller_gain_bp:.1f} & {r.se:.1f} & {r.t:.2f} & {r.seller_win_rate * 100:.0f}\\% \\\\"
        for r in s.itertuples()])
    c = pd.read_csv(RESULTS / "gbp_checks.csv")
    write_rows("gbp_checks", [f"{r.check} & {r.n:.0f} & {r.seller_gain_bp:.1f} & {r.t:.2f} \\\\" for r in c.itertuples()])
    pl = pd.read_csv(RESULTS / "placebo_straddles.csv")
    write_rows("placebo", [f"{label(r.pair.replace(' (event)', ''))}{' releases' if 'event' in r.pair else ', no event'} & {r.n:.0f} & {r.breakeven_bp:.1f} & {r.abs_move_bp:.1f} & {r.seller_gain_bp:.1f} & {r.se:.1f} & {r.share_of_breakeven * 100:.0f}\\% \\\\"
                           for r in pl.sort_values("pair").itertuples()])
    eq = pd.read_csv(RESULTS / "further_equivalence.csv")
    eq = eq[eq.pair == "All pairs"]
    write_rows("event_premium", [
        f"{r.sample} & {r.event_type} & {r.priced_bp2:,.0f} & {r.realised_bp2:,.0f} & {r.gap_bp2:,.0f} & {r.gap_se:,.0f} & [{r.low90:,.0f}, {r.high90:,.0f}] & {r.bound_bp2:,.0f} & {r.verdict} \\\\"
        for r in eq.itertuples()])
    measures = pd.read_csv(RESULTS / "further_premium_measures.csv")
    wide = measures.pivot_table(index="measure", columns=["prints", "group"], values=["estimate", "se"], sort=False)
    cell = lambda m, k, g: f"{wide.loc[m, ('estimate', k, g)]:.2f}" + (f" ({wide.loc[m, ('se', k, g)]:.2f})" if ("se", k, g) in wide.columns and pd.notna(wide.loc[m, ("se", k, g)]) else "")
    write_rows("premium_measures", [
        f"{m} & {cell(m, 'Baseline', 'No event')} & {cell(m, 'Baseline', 'Any event')} & {cell(m, 'All prints', 'No event')} & {cell(m, 'All prints', 'Any event')} \\\\" for m in wide.index])
    sb = pd.read_csv(RESULTS / "further_straddles_by_prints.csv")
    write_rows("straddles_prints", [
        f"{label(r.group)} & {r.prints} & {r.n:.0f} & {r.seller_gain_bp:.1f} & {r.se:.1f} & {r.t:.2f} \\\\" for r in sb[sb.group.isin(["GBPUSD", "EURUSD", "USDJPY"])].sort_values(["group", "prints"], ascending=[True, False]).itertuples()])
    smile = pd.read_csv(RESULTS / "further_smile.csv")
    write_rows("smile", [f"{r.group} & {r.units:,.0f} & {r.wing_minus_atm_vol_pts:.2f} & {r.se:.2f} \\\\" for r in smile.itertuples()])
    foreign = pd.read_csv(RESULTS / "further_event_variance_foreign.csv")
    foreign = foreign[foreign.event_type == "foreign"]
    write_rows("foreign", [f"{label(r.pair)} & {r.priced_bp2:,.0f} & {r.priced_se:,.0f} & {r.realised_bp2:,.0f} & {r.gap_bp2:,.0f} & {r.gap_se:,.0f} \\\\" for r in foreign.itertuples()])
    fresh = RESULTS / "new_events_straddles.csv"
    if fresh.exists():
        new = pd.read_csv(fresh)
        write_rows("new_events", [f"{label(r.group)} & {r.n:.0f} & {r.events:.0f} & {r.breakeven_bp:.1f} & {r.abs_move_bp:.1f} & {r.seller_gain_bp:.1f} & {r.se:.1f} & {r.t:.2f} \\\\" for r in new.itertuples()])
    rerun = RESULTS / "ibkr_rerun.csv"
    if rerun.exists():
        decimals = lambda name: 0 if "bp2" in name else 3 if "ratio" in name else 1
        cells = lambda v, s, n, d: f"{v:,.{d}f} & {s:,.{d}f} & {n:,.0f}"
        write_rows("ibkr_rerun", [
            f"{r.estimate.replace('bp2', 'bp$^2$').replace('EURUSD', 'EUR/USD').replace('GBPUSD', 'GBP/USD').replace('USDJPY', 'USD/JPY')} & {cells(r.value_main, r.se_main, r.n_main, decimals(r.estimate))} & {cells(r.value_ibkr, r.se_ibkr, r.n_ibkr, decimals(r.estimate))} \\\\"
            for r in pd.read_csv(rerun).itertuples()])
    fake = pd.read_csv(RESULTS / "later_fake_dates.csv")
    write_rows("fake_dates", [f"{r.outcome} & {r.mean_fake_bp2:,.0f} & {r.sd_fake_bp2:,.0f} & {r.p05:,.0f} & {r.p95:,.0f} & {r.reject_5pct * 100:.1f}\\% \\\\" for r in fake.itertuples()])
    separate = pd.read_csv(RESULTS / "later_no_event_expiries.csv")
    regression = pd.read_csv(RESULTS / "further_event_variance.csv").query("pair == 'All pairs'").set_index("event_type")
    write_rows("no_event_expiries", [
        f"{r.release} & {regression.loc[r.release, 'priced_bp2']:,.0f} & {r.priced_bp2:,.0f} ({r.priced_se:,.0f}) & {r.median_priced:,.0f} & {r.realised_bp2:,.0f} ({r.realised_se:,.0f}) & {r.gap_bp2:,.0f} ({r.gap_se:,.0f}) & {p_text(r.gap_p)} & {r.units:,.0f} \\\\" for r in separate.itertuples()])
    k = pd.read_csv(RESULTS / "kalshi_iqr_test.csv")
    write_rows("kalshi", [f"{r.outcome} & {r.coef:.3f} & {r.se:.3f} & {p_text(r.p)} & {r.observations:.0f} & {r.events:.0f} \\\\" for r in k.itertuples()])
    lv = pd.read_csv(RESULTS / "review_levels.csv")
    write_rows("review_levels", [f"{r.estimate.replace('%', chr(92) + '%')} & {r.coef:+.3f} & {r.se:.3f} & {p_text(r.p)} & {r.units:,.0f} \\\\" for r in lv.itertuples()])
    dv = pd.read_csv(RESULTS / "review_dispersion.csv")
    write_rows("review_dispersion", [
        f"{r.group} & {r.units:,.0f} & {r.mean_vr:.3f} & {r.median_vr:.3f} & {r.sd_vr:.3f} & {r.mean_log_vr:+.3f} & {r.jensen_gap:.3f} \\\\" for r in dv.itertuples()])


if __name__ == "__main__":
    main()
