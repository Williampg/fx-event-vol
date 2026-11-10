# Are FX Options Overpriced Around Macro Events? Evidence from the Public Swap Tape

William Pham Grevskott, November 2026. The paper is [`paper.pdf`](paper.pdf); its LaTeX source is in `report/`.

DTCC's public swap files include the strike, premium, notional, expiry and timestamp of individual OTC FX option trades, which is enough to recover implied volatility from real trades at no cost. This project uses them to ask whether short-dated EUR/USD, USD/JPY and GBP/USD options overcharge for scheduled US macro releases, by comparing the variance priced for each CPI, payrolls and FOMC release with the variance the release delivers. It follows on from my MSc thesis, which found that Kalshi prediction markets price these releases accurately but do not help forecast the FX jumps around them.

## Main findings

- No event premium is detected. Using the expiry-difference estimator of Dubinsky et al. (2019), priced and realised event variance are of similar size for all three releases and no gap is significant. However, an equivalence test against a bound of 25% of the priced variance is inconclusive for each, so the data neither detect a premium nor rule one out.
- The event effect on the log variance ratio is +0.008 (s.e. 0.055), and +0.047 (s.e. 0.066) in levels, which is the scale of the fair-pricing null. Because event options have more dispersed outcomes, the log scale leans towards finding them expensive, so on the right scale they were if anything slightly cheap. The levels check is exploratory.
- Whether options carry a general premium depends on the measure: delta-hedged buyers lose about 2bp and the median variance ratio is below one, but the mean variance ratio is above one.
- About three quarters of usable rows are package legs or prime brokerage trades. The event estimate barely changes without them, but the general premium halves and a GBP/USD straddle seller gain weakens.
- The method passes a placebo on 999 fake release calendars, where the gap test rejects 4.8% of the time at 5% and every real release is priced above all of them. Reading the lump from no-event expiries alone gives a large negative FOMC gap on means, which looks mainly like a weakness of that estimator and is kept as a lead that FOMC options may have been cheap.
- The conclusions survive the gaps in the main spot series: rerunning on complete IBKR spot adds 906 units and moves the main estimate from +0.008 to -0.011.
- Kalshi's implied dispersion does not help to price the event straddle.

The tests and the rules for calling a result robust are set out in `reference/test_plan.md`, with each later addition dated and labelled.

## Repository structure

```
reference/    test plan, macro event dates and foreign central bank dates
src/config.py paths and currency pairs
src/data/     downloads DTCC files, rates and spot, builds clean option tables
src/analysis/ option pricing, event study, straddles, Kalshi test and further tests
src/report/   tables, figures and the LaTeX build
results/      output tables
report/       LaTeX source, generated tables and figures
tests/        unit tests
```

## Reproducing the results

Spot prices to July 2026, event dates and Kalshi quotes come from my MSc thesis data, so `--thesis-dir` must point at that folder.

```
pip install -r requirements.txt
python run_all.py --thesis-dir /path/to/thesis/data/folder
python -m pytest tests
```

Raw DTCC files are not stored here, and DTCC appears to keep only about two years of files, so older dates may no longer be available. The IBKR rerun (`src.analysis.ibkr_rerun`) needs an IBKR account and runs only if those data are present, since IBKR data cannot be redistributed.

This is research, not investment advice.
