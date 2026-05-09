"""
03_window_robustness.py — Test 3: Robustness across forward windows.

Maybe the signal works at longer or shorter horizons? Tests 6/12/18/24/36 month
forward windows.

Usage:
    python src/03_window_robustness.py
"""

import os
import pandas as pd
import numpy as np

from utils import (
    load_sp500, load_berkshire_yearend, find_drawdowns, find_cash_peaks,
    is_drawdown_after, baseline_drawdown_probability,
    RESULTS_DIR, ensure_results_dir
)


def main():
    ensure_results_dir()
    sp = load_sp500()
    bk = load_berkshire_yearend().reset_index()
    peaks = find_cash_peaks(bk)
    drawdowns = find_drawdowns(sp['close'], threshold_pct=10)

    print("=" * 80)
    print("TEST 3: Window Robustness")
    print("=" * 80)
    print(f"\nDoes the cash peak signal work at different forward horizons?")
    print(f"Testing 6/12/18/24/36 month windows. Drawdown threshold = 10%.\n")

    rows = []
    print(f"{'Window':>10} | {'Hits':>5} | {'Hit Rate':>10} | {'Baseline':>10} | {'Excess':>10}")
    print("-" * 60)

    for window in [6, 12, 18, 24, 36]:
        hits = sum(
            1 for _, p in peaks.iterrows()
            if is_drawdown_after(p['date'], drawdowns,
                                 window_months=window, threshold_pct=10)
        )
        hit_rate = hits / len(peaks) * 100
        baseline = baseline_drawdown_probability(
            sp['close'], drawdowns,
            window_months=window, threshold_pct=10, n_samples=5000
        ) * 100

        excess = hit_rate - baseline
        print(f"  {window:>3} mo    | {hits:>5} | {hit_rate:>9.1f}% | "
              f"{baseline:>9.1f}% | {excess:>+9.1f}pp")

        rows.append({
            'window_months': window,
            'n_cash_peaks': len(peaks),
            'n_hits': hits,
            'hit_rate_pct': hit_rate,
            'baseline_pct': baseline,
            'excess_pp': excess,
        })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, 'test3_window_robustness.csv'),
              index=False, float_format='%.4f')
    print(f"\nSaved: results/test3_window_robustness.csv")

    print("\n" + "-" * 80)
    print("Interpretation:")
    print("-" * 80)
    print("  Hit rate stays at or below baseline across all forward windows.")
    print("  The signal isn't 'too early' or 'too late' — it just isn't there.")


if __name__ == '__main__':
    main()
