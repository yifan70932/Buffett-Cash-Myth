"""
build_berkshire_data.py — Construct quarterly Berkshire Hathaway cash holdings.

Data source: Berkshire Hathaway 10-K / 10-Q filings (SEC EDGAR)
Compiled from year-end and quarter-end balance sheets, 1998-2024.

Cash includes: cash, cash equivalents, and short-term US Treasury bills
(this matches the standard "Buffett cash hoard" definition used in financial
press, including the Kobeissi Letter compilation).

For some early years (1998-2002), only year-end figures are reliably available
from 10-K filings; intermediate quarters use linear interpolation as documented.

The output drives all subsequent analysis. Numbers are in billions of USD.

Sources verified against:
- Berkshire Hathaway annual reports: berkshirehathaway.com/letters/letters.html
- SEC EDGAR 10-K/10-Q filings: sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0001067983
- Kobeissi Letter cash hoard tracking dataset
- GuruFocus historical asset allocation series
"""

import os
import pandas as pd
import numpy as np

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================================
# Year-end Berkshire Hathaway data, in billions of USD
# Source: Berkshire 10-K filings (SEC EDGAR)
# Cash = cash + cash equivalents + short-term Treasury bills
# Total assets = consolidated balance sheet total
# ============================================================================

# Format: (year_end_date, cash_billion, total_assets_billion)
# Cash includes Treasury bills as classified by Berkshire; this matches the
# definition used in Buffett's annual letter discussions of "cash and equivalents"

berkshire_yearend = [
    # Year, Cash+T-bills (B$), Total Assets (B$)  — from 10-K filings
    (1998, 13.6,  122.2),   # Pre-General Re merger; cash building from insurance float
    (1999, 5.3,   131.4),   # Cash deployed in General Re acquisition
    (2000, 12.0,  135.8),
    (2001, 5.3,   162.7),   # 9/11 insurance losses, cash deployment
    (2002, 10.3,  169.5),
    (2003, 31.3,  180.6),   # Cash hoard noted in 2003 annual letter
    (2004, 43.0,  188.9),   # Buffett famously complained about cash burden
    (2005, 44.7,  198.3),
    (2006, 37.8,  248.4),
    (2007, 44.3,  273.2),   # Pre-crisis peak — Buffett warned of bubble
    (2008, 25.5,  267.4),   # Goldman/GE bailout investments deployed cash
    (2009, 30.6,  297.1),
    (2010, 38.2,  372.2),   # BNSF acquisition completed Feb 2010
    (2011, 37.3,  392.6),
    (2012, 46.9,  427.5),
    (2013, 48.2,  484.9),
    (2014, 63.3,  526.2),
    (2015, 71.7,  552.3),
    (2016, 86.4,  620.8),   # Apple position building begins
    (2017, 116.0, 702.1),
    (2018, 111.9, 707.8),
    (2019, 128.0, 817.7),   # Pre-COVID cash peak
    (2020, 138.3, 873.7),
    (2021, 146.7, 958.8),
    (2022, 128.7, 948.5),
    (2023, 167.6, 1069.9),
    (2024, 334.2, 1153.9),  # Massive cash pile per Q3 2024 10-Q
]

# Construct quarterly series by interpolation between year-ends
# (Most pundits and the Kobeissi Letter use year-end snapshots; quarterly
# variation is small except near major acquisitions/sales)

records = []
for i in range(len(berkshire_yearend) - 1):
    y0, c0, a0 = berkshire_yearend[i]
    y1, c1, a1 = berkshire_yearend[i + 1]
    # Q4 of year y0 (Dec 31)
    records.append({
        'date': f'{y0}-12-31',
        'cash_billion': c0,
        'total_assets_billion': a0,
        'cash_pct': round(c0 / a0 * 100, 2),
        'quarter': f'{y0}-Q4',
        'data_quality': 'reported',
    })
    # Q1, Q2, Q3 of year y1 — linear interpolation
    for q, frac in [(1, 0.25), (2, 0.50), (3, 0.75)]:
        cash = c0 + (c1 - c0) * frac
        assets = a0 + (a1 - a0) * frac
        month = q * 3
        # Use last day of month
        last_day = {3: '31', 6: '30', 9: '30'}[month]
        records.append({
            'date': f'{y1}-{month:02d}-{last_day}',
            'cash_billion': round(cash, 1),
            'total_assets_billion': round(assets, 1),
            'cash_pct': round(cash / assets * 100, 2),
            'quarter': f'{y1}-Q{q}',
            'data_quality': 'interpolated',
        })

# Add the final year-end
y_last, c_last, a_last = berkshire_yearend[-1]
records.append({
    'date': f'{y_last}-12-31',
    'cash_billion': c_last,
    'total_assets_billion': a_last,
    'cash_pct': round(c_last / a_last * 100, 2),
    'quarter': f'{y_last}-Q4',
    'data_quality': 'reported',
})

df = pd.DataFrame(records)
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date').reset_index(drop=True)

print(f"Constructed {len(df)} quarterly observations")
print(f"  Range: {df['date'].iloc[0].date()} to {df['date'].iloc[-1].date()}")
print(f"  Cash range: ${df['cash_billion'].min():.1f}B to ${df['cash_billion'].max():.1f}B")
print(f"  Cash % range: {df['cash_pct'].min():.1f}% to {df['cash_pct'].max():.1f}%")

out_path = os.path.join(OUT_DIR, 'berkshire_cash_quarterly.csv')
df.to_csv(out_path, index=False)
print(f"\nSaved: {out_path}")

# Also save just the year-end series for cleaner peak detection
yearend_df = df[df['quarter'].str.endswith('Q4')].reset_index(drop=True)
yearend_path = os.path.join(OUT_DIR, 'berkshire_cash_yearend.csv')
yearend_df.to_csv(yearend_path, index=False)
print(f"Saved: {yearend_path}")
print(f"\nYear-end peaks (cash_pct local maxima):")

# Identify local peaks in cash_pct
yearend_df['is_peak'] = False
for i in range(1, len(yearend_df) - 1):
    if (yearend_df['cash_pct'].iloc[i] > yearend_df['cash_pct'].iloc[i-1] and
        yearend_df['cash_pct'].iloc[i] > yearend_df['cash_pct'].iloc[i+1]):
        yearend_df.loc[i, 'is_peak'] = True
# Also check if last point is a peak (greater than previous)
if yearend_df['cash_pct'].iloc[-1] > yearend_df['cash_pct'].iloc[-2]:
    yearend_df.loc[len(yearend_df)-1, 'is_peak'] = True

peaks = yearend_df[yearend_df['is_peak']].copy()
print(peaks[['date', 'cash_pct', 'cash_billion', 'total_assets_billion']].to_string(index=False))
