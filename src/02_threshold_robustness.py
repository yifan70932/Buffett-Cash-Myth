"""
02_threshold_robustness.py — Test 2: Robustness across drawdown thresholds.

Tests whether the conclusion changes if we vary the drawdown threshold.
Maybe cash peaks predict bigger crashes (≥20%) better than smaller dips (≥5%)?

Tests 5 thresholds: 5%, 10%, 15%, 20%, 25%.

Usage:
    python src/02_threshold_robustness.py

Output:
    - Console: hit rate vs baseline at each threshold
    - results/test2_threshold_robustness.csv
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

    print("=" * 80)
    print("TEST 2: Threshold Robustness")
    print("=" * 80)
    print(f"\nDoes the cash peak signal work better for bigger crashes?")
    print(f"Testing 5 drawdown thresholds: 5%, 10%, 15%, 20%, 25%\n")

    rows = []
    print(f"{'Threshold':>10} | {'Hits':>5} | {'Hit Rate':>10} | {'Baseline':>10} | {'Excess':>10}")
    print("-" * 60)

    for threshold in [5, 10, 15, 20, 25]:
        drawdowns = find_drawdowns(sp['close'], threshold_pct=threshold)
        hits = sum(
            1 for _, p in peaks.iterrows()
            if is_drawdown_after(p['date'], drawdowns,
                                 window_months=12, threshold_pct=threshold)
        )
        hit_rate = hits / len(peaks) * 100
        baseline = baseline_drawdown_probability(
            sp['close'], drawdowns,
            window_months=12, threshold_pct=threshold, n_samples=5000
        ) * 100

        excess = hit_rate - baseline
        print(f"  ≥{threshold:>2}%      | {hits:>5} | {hit_rate:>9.1f}% | "
              f"{baseline:>9.1f}% | {excess:>+9.1f}pp")

        rows.append({
            'threshold_pct': threshold,
            'n_drawdowns_total': len(drawdowns),
            'n_cash_peaks': len(peaks),
            'n_hits': hits,
            'hit_rate_pct': hit_rate,
            'baseline_pct': baseline,
            'excess_pp': excess,
        })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, 'test2_threshold_robustness.csv'),
              index=False, float_format='%.4f')
    print(f"\nSaved: results/test2_threshold_robustness.csv")

    print("\n" + "-" * 80)
    print("Interpretation:")
    print("-" * 80)
    if all(r['excess_pp'] < 5 for r in rows):
        print("  Across ALL drawdown thresholds, hit rate ≤ baseline.")
        print("  The signal does not work better for bigger crashes — it doesn't work at all.")
    else:
        thr_best = max(rows, key=lambda r: r['excess_pp'])
        print(f"  Best threshold: ≥{thr_best['threshold_pct']}% "
              f"(excess: {thr_best['excess_pp']:+.1f}pp)")


if __name__ == '__main__':
    main()
