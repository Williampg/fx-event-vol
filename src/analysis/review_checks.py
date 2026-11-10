"""Checks added on 6 November 2026, after rereading the first draft. Exploratory by the plan's rules.

The main regression uses the log of the variance ratio. A fair-pricing null says that expected
realised variance equals implied variance, which is a statement about the mean of VR, while the
mean of ln VR sits below ln E[VR] by about half the squared coefficient of variation of VR. If
event options have more dispersed outcomes, the log regression leans towards finding them
expensive even when they are fairly priced on average. So this module re-estimates the event
effect on VR in levels, with the same controls and two-way clustering.

    python -m src.analysis.review_checks
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.event_study import cluster_fit
from src.config import RESULTS

CONTROLS = "has_event + np.log(days) + C(pair)"


def jensen_gap(g: pd.DataFrame) -> float:
    """ln E[VR] minus E[ln VR]: the part of the log mean that comes from dispersion alone."""
    return float(np.log(g.variance_ratio.mean()) - g.log_vr.mean())


def main() -> None:
    """Write the level and log estimates of the event effect, and the dispersion of VR in each group."""
    u = pd.read_csv(RESULTS / "units.csv")
    lo, hi = u.variance_ratio.quantile([0.01, 0.99])
    u["vr_winsorised"] = u.variance_ratio.clip(lo, hi)
    rows = []
    for name, y in [("ln VR (the paper's main estimate)", "log_vr"), ("VR in levels", "variance_ratio"),
                    ("VR in levels, winsorised at 1% and 99%", "vr_winsorised")]:
        fit = cluster_fit(f"{y} ~ {CONTROLS}", u)
        rows.append({"estimate": name, "coef": fit.params["has_event"], "se": fit.bse["has_event"],
                     "p": fit.pvalues["has_event"], "units": int(fit.nobs)})
    pd.DataFrame(rows).to_csv(RESULTS / "review_levels.csv", index=False)
    groups = [{"group": "No event" if flag == 0 else "Any event", "units": len(g), "mean_vr": g.variance_ratio.mean(),
               "median_vr": g.variance_ratio.median(), "sd_vr": g.variance_ratio.std(), "mean_log_vr": g.log_vr.mean(),
               "jensen_gap": jensen_gap(g)} for flag, g in u.groupby("has_event")]
    pd.DataFrame(groups).to_csv(RESULTS / "review_dispersion.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(pd.DataFrame(groups).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
