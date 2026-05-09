"""
01_hit_rate.py — Test 1: Hit rate analysis of cash peaks vs subsequent drawdowns.

Tests the core claim: "When Berkshire's cash hoard hits a local peak, a stock
market crash follows within 12 months."

For each of the 8 cash peaks identified, we check whether a ≥10% S&P 500
drawdown began within 12 months. The hit rate is then compared to the
unconditional baseline probability — the chance that any random calendar date
is followed by a drawdown within the same window.

If the cash peak signal is informative, hit_rate should be substantially
above baseline. If it is not informative, hit_rate ≈ baseline.

Usage:
    python src/01_hit_rate.py

Output:
    - Console: event-by-event hit/miss table + comparison vs baseline
    - results/test1_event_hits.csv
    - results/test1_summary.csv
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

    print("=" * 80)
    print("TEST 1: Hit Rate Analysis — Cash Peaks vs Subsequent Drawdowns")
    print("=" * 80)

    drawdowns = find_drawdowns(sp['close'], threshold_pct=10)
    peaks = find_cash_peaks(bk)
    print(f"\n{len(peaks)} Berkshire cash/asset ratio peaks identified")
    print(f"{len(drawdowns)} S&P 500 drawdowns ≥10% identified (1990-2024)\n")

    # Per-event analysis
    rows = []
    for _, peak in peaks.iterrows():
        peak_date = peak['date']
        cash_pct = peak['cash_pct']
        # Look 12 months ahead
        window_end = peak_date + pd.Timedelta(days=365)
        relevant = drawdowns[
            (drawdowns['peak_date'] >= peak_date) &
            (drawdowns['peak_date'] <= window_end) &
            (drawdowns['decline_pct'] <= -10)
        ]
        hit = len(relevant) > 0
        if hit:
            first = relevant.iloc[0]
            mark = '✓ HIT'
            decl = f"{first['decline_pct']:.1f}%"
            dd_start = first['peak_date'].strftime('%Y-%m-%d')
        else:
            mark = '✗ MISS'
            decl = '—'
            dd_start = '—'
        rows.append({
            'cash_peak_date': peak_date,
            'cash_pct': cash_pct,
            'cash_billion': peak['cash_billion'],
            'hit_within_12mo': hit,
            'subsequent_drawdown_start': dd_start,
            'subsequent_decline_pct': decl,
        })
        print(f"  {peak_date.strftime('%Y-%m-%d')}  cash={cash_pct:5.2f}%  "
              f"({peak['cash_billion']:6.1f}B)  →  {mark:6}  {decl}")

    hits = sum(1 for r in rows if r['hit_within_12mo'])
    n_events = len(rows)
    hit_rate = hits / n_events * 100

    # Baseline
    print(f"\nComputing baseline probability (10,000 random samples)...")
    baseline = baseline_drawdown_probability(
        sp['close'], drawdowns,
        window_months=12, threshold_pct=10, n_samples=10000,
    ) * 100

    print("\n" + "-" * 80)
    print("RESULT")
    print("-" * 80)
    print(f"Cash-peak hit rate:       {hits}/{n_events} = {hit_rate:.1f}%")
    print(f"Unconditional baseline:   {baseline:.1f}%")
    print(f"Excess predictive power:  {hit_rate - baseline:+.1f} percentage points")
    print()

    if abs(hit_rate - baseline) < 5:
        verdict = ("Cash-peak hit rate is statistically indistinguishable from baseline.\n"
                   "  → Cash-peak signal carries NO predictive information about drawdowns.")
    elif hit_rate > baseline + 10:
        verdict = "Cash peaks may carry some predictive information."
    else:
        verdict = "Difference is small; signal at best marginal."
    print(verdict)

    # Save
    df_events = pd.DataFrame(rows)
    df_events.to_csv(os.path.join(RESULTS_DIR, 'test1_event_hits.csv'),
                      index=False)

    summary = pd.DataFrame([{
        'n_cash_peaks': n_events,
        'n_hits': hits,
        'hit_rate_pct': hit_rate,
        'baseline_prob_pct': baseline,
        'excess_pp': hit_rate - baseline,
        'window_months': 12,
        'drawdown_threshold_pct': 10,
    }])
    summary.to_csv(os.path.join(RESULTS_DIR, 'test1_summary.csv'),
                    index=False, float_format='%.4f')
    print(f"\nSaved: results/test1_event_hits.csv")
    print(f"Saved: results/test1_summary.csv")


if __name__ == '__main__':
    main()
