# Further tests: FX event volatility

## What counts as robust

Fixed on 3 November 2026, before any of these tests was run. A result is called robust only if it passes all of these:

1. **Two kinds of inference agree.** Significant at 5% under both an analytic standard error and a randomisation test.
2. **Multiple testing.** It survives a Holm correction across the main tests listed below, at 5%.
3. **No single year.** Dropping any one year does not flip the sign or take p above 0.10.
4. **No single event.** Dropping the most influential event does not flip the sign.
5. **Clean placebo.** The matching placebo shows no effect of similar size.

A result that passes some of these is called suggestive. Anything else is reported as no evidence. Tests added after seeing results are labelled exploratory and cannot be called robust.

## Main tests

1. **Event variance by expiry.** After Dubinsky, Johannes, Kaeck and Seeger (2019), compare options on the same pair and trade date with different expiries, to estimate the variance priced for each CPI, payrolls and FOMC release. Compare with the same regression on realised variance.
2. **Delta-hedged gains.** After Bakshi and Kapadia (2003) and Low and Zhang (2005), compute each option's gain when hedged hourly, scaled by spot. Compare options with and without an event.
3. **Wild cluster bootstrap.** Re-test the main event effect by expiry week, for reliable inference with few clusters (MacKinnon and Webb).
4. **New events.** Repeat the straddle test on the releases after 3 July 2026, which were unseen when the earlier leads were found.

## Supporting measures

- Implementation cost from how far same-day prints for the same option differ.

## Added 3 November 2026, after seeing the first results

**Change of sample, made after seeing a rough check.** The baseline drops rows that DTCC flags as package legs or prime brokerage trades, because a leg's premium can be an allocation of a package price and a prime brokerage trade can be reported more than once. The rough check showed that this leaves the main event estimate almost unchanged and weakens the GBP/USD lead. Results on all prints are always shown beside it.

**Claims of no effect.** A claim of no effect now needs a 90% interval inside a stated bound (two one-sided tests at 5%). The bound for an event premium is 25% of the variance priced for that kind of release. A result inside neither test is called inconclusive. The main estimate is reported per release in bp squared, not only as a share of the option's total variance.

**Exploratory, seen before being written down.**
- Means of the variance ratio, and how the general premium depends on the measure.
- Standard errors that allow for overlapping option lives: two-way clustering and a monthly block bootstrap.
- The same pair, same day comparison across expiries.

**Exploratory, not yet seen.**
- ECB, Bank of England and Bank of Japan decisions, added to the control group's definition.
- Treating an option as ambiguous when a release falls between the Tokyo and New York cuts.
- Whether event options show more smile than other options, which would mean at-the-money volatility understates implied variance more for them.

**Added 4 November 2026, seen before being written down.** Rerunning the main tests on IBKR spot, once all 105 weeks were downloaded. The full download showed holes in the main series that the partial one had not, including two EUR/USD releases with no data. The main results stay on the public series, and the rerun is a check.
