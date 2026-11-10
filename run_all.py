"""Run the whole project in order. Use --skip-download to reuse data already on disk.

The spot prices, event dates and Kalshi quotes come from the MSc thesis data folder.
"""
from __future__ import annotations

import argparse
import subprocess
import sys

from src.config import RAW

DOWNLOADS = ["src.data.download_dtcc", "src.data.download_rates", "src.data.download_spot"]


def run(module: str, *extra: str) -> None:
    """Run one module, stopping everything if it fails."""
    print(f"\n=== {module}", flush=True)
    subprocess.run([sys.executable, "-m", module, *extra], check=True)


def main() -> None:
    """Run every step in order: data, analysis, then the report."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--thesis-dir", required=True)
    p.add_argument("--skip-download", action="store_true")
    args = p.parse_args()
    for module in [] if args.skip_download else DOWNLOADS:
        run(module)
    run("src.data.build_options")
    run("src.data.build_spot", "--thesis-dir", args.thesis_dir)
    run("src.analysis.event_study")
    run("src.analysis.straddle_checks")
    run("src.analysis.kalshi_test", "--thesis-dir", args.thesis_dir)
    run("src.analysis.further_tests")
    run("src.analysis.later_tests")
    if (RAW / "ibkr").exists():
        run("src.analysis.ibkr_rerun")
    run("src.analysis.review_checks")
    for module in ["src.report.make_tables", "src.report.make_figures", "src.report.build_report"]:
        run(module)


if __name__ == "__main__":
    main()
