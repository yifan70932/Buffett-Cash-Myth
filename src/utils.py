"""
utils.py — Shared utilities for Buffett cash hoard tests.

Author: Yifan
License: MIT
"""

import os
import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')

RANDOM_SEED = 42


# ============================================================================
# Data loading
# ============================================================================

def load_sp500():
    """Load S&P 500 daily close prices."""
    df = pd.read_csv(os.path.join(DATA_DIR, 'real_sp500_daily.csv'))
    df['date'] = pd.to_datetime(df['date'])
    return df.set_index('date').sort_index()


def load_berkshire_quarterly():
    """Load Berkshire quarterly cash data."""
    df = pd.read_csv(os.path.join(DATA_DIR, 'berkshire_cash_quarterly.csv'))
    df['date'] = pd.to_datetime(df['date'])
    return df.set_index('date').sort_index()


def load_berkshire_yearend():
    """Load Berkshire year-end cash data only (cleaner peak detection)."""
    df = pd.read_csv(os.path.join(DATA_DIR, 'berkshire_cash_yearend.csv'))
    df['date'] = pd.to_datetime(df['date'])
    return df.set_index('date').sort_index()


def load_vix():
    """Load monthly VIX data."""
    df = pd.read_csv(os.path.join(DATA_DIR, 'vix_monthly.csv'))
    df['date'] = pd.to_datetime(df['date'])
    return df.set_index('date').sort_index()


def load_cape():
    """Load monthly Shiller CAPE data."""
    df = pd.read_csv(os.path.join(DATA_DIR, 'cape_monthly.csv'))
    df['date'] = pd.to_datetime(df['date'])
    return df.set_index('date').sort_index()


# ============================================================================
# Drawdown detection
# ============================================================================

def find_drawdowns(price_series, threshold_pct=10):
    """
    Find all drawdown episodes where peak-to-trough decline exceeds threshold.

    Returns DataFrame with peak_date, trough_date, peak_price, trough_price,
    decline_pct, recovery_date, duration_days.
    """
    s = price_series.copy()
    cummax = s.cummax()
    drawdown_pct = (s / cummax - 1) * 100  # negative values

    # Identify peak/trough pairs
    episodes = []
    in_drawdown = False
    peak_idx = None
    peak_price = None
    trough_idx = None
    trough_price = None

    for i in range(len(s)):
        d = drawdown_pct.iloc[i]
        if not in_drawdown:
            # We're at or near a peak
            if d < -0.001:  # just started a small dip
                in_drawdown = True
                # peak was the cummax just before
                peak_idx = cummax.iloc[:i+1].idxmax()
                peak_price = s.loc[peak_idx]
                trough_idx = s.index[i]
                trough_price = s.iloc[i]
        else:
            # We're in a drawdown — track the trough
            if s.iloc[i] < trough_price:
                trough_idx = s.index[i]
                trough_price = s.iloc[i]
            # Check if we've recovered to the peak
            if s.iloc[i] >= peak_price:
                # Episode ended
                decline = (trough_price / peak_price - 1) * 100
                if abs(decline) >= threshold_pct:
                    episodes.append({
                        'peak_date': peak_idx,
                        'trough_date': trough_idx,
                        'recovery_date': s.index[i],
                        'peak_price': peak_price,
                        'trough_price': trough_price,
                        'decline_pct': decline,
                        'duration_days': (s.index[i] - peak_idx).days,
                        'time_to_trough_days': (trough_idx - peak_idx).days,
                    })
                in_drawdown = False
                peak_idx = None
                trough_idx = None

    # If still in drawdown at end of data
    if in_drawdown:
        decline = (trough_price / peak_price - 1) * 100
        if abs(decline) >= threshold_pct:
            episodes.append({
                'peak_date': peak_idx,
                'trough_date': trough_idx,
                'recovery_date': pd.NaT,
                'peak_price': peak_price,
                'trough_price': trough_price,
                'decline_pct': decline,
                'duration_days': np.nan,
                'time_to_trough_days': (trough_idx - peak_idx).days,
            })

    return pd.DataFrame(episodes)


# ============================================================================
# Cash peak detection
# ============================================================================

def find_cash_peaks(yearend_df):
    """
    Identify local maxima in Berkshire's cash/total-assets ratio.

    A point is a peak if its cash_pct is greater than both adjacent year-ends.
    The most recent point is also flagged if it exceeds its predecessor.
    """
    s = yearend_df['cash_pct'].values
    peaks = []
    for i in range(1, len(s) - 1):
        if s[i] > s[i-1] and s[i] > s[i+1]:
            peaks.append(i)
    # Last point check
    if len(s) >= 2 and s[-1] > s[-2]:
        peaks.append(len(s) - 1)

    return yearend_df.iloc[peaks].copy()


# ============================================================================
# Hit rate analysis
# ============================================================================

def is_drawdown_after(peak_date, drawdowns, window_months=12, threshold_pct=10):
    """
    Check whether a drawdown of at least `threshold_pct` started within
    `window_months` of `peak_date`.
    """
    window_end = peak_date + pd.Timedelta(days=int(window_months * 30.44))
    relevant = drawdowns[
        (drawdowns['peak_date'] >= peak_date) &
        (drawdowns['peak_date'] <= window_end) &
        (drawdowns['decline_pct'] <= -threshold_pct)
    ]
    return len(relevant) > 0


def baseline_drawdown_probability(price_series, drawdowns, window_months=12,
                                   threshold_pct=10, n_samples=10000,
                                   seed=RANDOM_SEED):
    """
    Estimate the unconditional probability that a random calendar date
    is followed by a drawdown of at least `threshold_pct` starting within
    `window_months`.

    This is the baseline against which the cash-peak signal must be compared.
    """
    rng = np.random.default_rng(seed)
    # Sample valid start dates (need at least window_months of forward data)
    cutoff = price_series.index[-1] - pd.Timedelta(days=int(window_months * 30.44))
    valid_dates = price_series.index[price_series.index <= cutoff]

    sampled = rng.choice(len(valid_dates), size=n_samples, replace=True)
    hit_count = 0
    for idx in sampled:
        date = valid_dates[idx]
        if is_drawdown_after(date, drawdowns, window_months, threshold_pct):
            hit_count += 1

    return hit_count / n_samples


def ensure_results_dir():
    os.makedirs(RESULTS_DIR, exist_ok=True)


if __name__ == '__main__':
    sp = load_sp500()
    bk = load_berkshire_yearend()
    vix = load_vix()
    cape = load_cape()
    print(f"S&P 500: {len(sp)} obs, {sp.index[0].date()} to {sp.index[-1].date()}")
    print(f"Berkshire year-end: {len(bk)} obs, "
          f"{bk.index[0].date()} to {bk.index[-1].date()}")
    print(f"VIX monthly: {len(vix)} obs")
    print(f"CAPE monthly: {len(cape)} obs")

    print("\nDrawdown episodes (≥10%) on S&P 500:")
    dd = find_drawdowns(sp['close'], threshold_pct=10)
    print(dd[['peak_date', 'trough_date', 'decline_pct', 'duration_days']].to_string(index=False))

    print(f"\nN drawdowns (≥10%): {len(dd)}")
    print(f"\nBerkshire cash peaks:")
    peaks = find_cash_peaks(bk.reset_index())
    print(peaks[['date', 'cash_pct', 'cash_billion']].to_string(index=False))
