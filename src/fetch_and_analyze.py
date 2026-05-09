#!/usr/bin/env python3
"""
fetch_and_analyze.py — All-in-one entry point.

Runs all five tests and generates all figures, in order, using the
pre-packaged data files in ../data/.

For users who want to fetch fresh S&P 500 data from Yahoo Finance,
this script will optionally do so when run with --refresh-sp500.

Usage:
    python src/fetch_and_analyze.py
    python src/fetch_and_analyze.py --refresh-sp500

Outputs:
    - results/test1_summary.csv          - Hit rate analysis
    - results/test1_event_hits.csv       - Per-event hit/miss table
    - results/test2_threshold_robustness.csv
    - results/test3_window_robustness.csv
    - results/test4_logistic.csv
    - results/test5_indicator_comparison.csv
    - figures/fig1_overlay.png           - Hero figure
    - figures/fig2_event_waterfall.png
    - figures/fig3_robustness_heatmap.png
    - figures/fig4_roc_comparison.png
    - figures/fig5_auc_bars.png
    - SUMMARY.txt                         - Console output captured

Author: Yifan
License: MIT
"""

import argparse
import os
import sys
import io
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh-sp500', action='store_true',
                        help='Re-download S&P 500 data from Yahoo Finance')
    args = parser.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(here)

    # Optional: re-fetch S&P 500
    if args.refresh_sp500:
        print("=" * 80)
        print("Refreshing S&P 500 data from Yahoo Finance...")
        print("=" * 80)
        try:
            import yfinance as yf
            import pandas as pd
            sp = yf.download('^GSPC', start='1990-01-01', end='2025-01-01',
                             progress=False, auto_adjust=True)
            if isinstance(sp.columns, pd.MultiIndex):
                sp = sp['Close'].iloc[:, 0].to_frame('close')
            else:
                sp = sp[['Close']].rename(columns={'Close': 'close'})
            sp.reset_index().rename(columns={'Date': 'date'}).to_csv(
                os.path.join(repo, 'data', 'real_sp500_daily.csv'),
                index=False, float_format='%.4f',
            )
            print(f"  Refreshed: {len(sp)} obs")
        except ImportError:
            print("ERROR: yfinance not installed. pip install yfinance")
            sys.exit(1)
        except Exception as e:
            print(f"WARNING: Could not refresh S&P 500. Using cached data. ({e})")

    # Capture all stdout to SUMMARY.txt as we go
    summary_parts = []

    def run_step(name, module):
        print()
        print("\n" + "=" * 80)
        print(f"  Running {name}...")
        print("=" * 80)
        result = subprocess.run(
            [sys.executable, os.path.join(here, module)],
            capture_output=True, text=True
        )
        print(result.stdout)
        if result.returncode != 0:
            print("STDERR:", result.stderr)
            sys.exit(1)
        summary_parts.append(f"\n{'=' * 80}\n  {name}\n{'=' * 80}\n")
        summary_parts.append(result.stdout)

    # Run all five tests
    run_step("Test 1: Hit Rate Analysis", "01_hit_rate.py")
    run_step("Test 2: Threshold Robustness", "02_threshold_robustness.py")
    run_step("Test 3: Window Robustness", "03_window_robustness.py")
    run_step("Test 4: Logistic Regression + AUC", "04_logistic_regression.py")
    run_step("Test 5: Indicator Comparison", "05_indicator_comparison.py")

    # Generate figures
    print("\n" + "=" * 80)
    print("  Generating figures...")
    print("=" * 80)
    result = subprocess.run(
        [sys.executable, os.path.join(here, 'make_figures.py')],
        capture_output=True, text=True
    )
    print(result.stdout)

    # Save summary
    summary_path = os.path.join(repo, 'results', 'SUMMARY.txt')
    with open(summary_path, 'w') as f:
        f.write(''.join(summary_parts))
    print(f"\nFull summary saved to: {summary_path}")
    print("\nAll done!")


if __name__ == '__main__':
    main()
