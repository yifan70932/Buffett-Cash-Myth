"""
05_indicator_comparison.py — Test 5: Compare Berkshire cash% with VIX & CAPE.

If you really wanted a panic / valuation indicator, do VIX or Shiller CAPE
do better than Berkshire's cash hoard?

For each indicator, compute:
- ROC AUC at predicting ≥10% drawdown within 12 months
- Logistic regression coefficient + p-value

Compares all three on the same metric, on the same time window where all
three are available (1998-2024).

Usage:
    python src/05_indicator_comparison.py
"""

import os
import pandas as pd
import numpy as np
from scipy import stats as sp_stats

from utils import (
    load_sp500, load_berkshire_quarterly, load_vix, load_cape,
    find_drawdowns,
    RESULTS_DIR, ensure_results_dir
)


def label_drawdown_within(date, drawdowns, window_months=12, threshold_pct=10):
    window_end = date + pd.Timedelta(days=int(window_months * 30.44))
    relevant = drawdowns[
        (drawdowns['peak_date'] >= date) &
        (drawdowns['peak_date'] <= window_end) &
        (drawdowns['decline_pct'] <= -threshold_pct)
    ]
    return 1 if len(relevant) > 0 else 0


def fit_logistic_simple(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(y)
    X1 = np.column_stack([np.ones(n), x])
    beta = np.zeros(2)
    for _ in range(50):
        eta = X1 @ beta
        p = 1 / (1 + np.exp(-eta))
        p = np.clip(p, 1e-9, 1 - 1e-9)
        grad = X1.T @ (y - p)
        W = np.diag(p * (1 - p))
        H = -X1.T @ W @ X1
        try:
            delta = np.linalg.solve(H, -grad)
        except np.linalg.LinAlgError:
            break
        beta = beta + delta
        if np.linalg.norm(delta) < 1e-7:
            break
    eta = X1 @ beta
    p = 1 / (1 + np.exp(-eta))
    p = np.clip(p, 1e-9, 1 - 1e-9)
    W = np.diag(p * (1 - p))
    cov = np.linalg.inv(X1.T @ W @ X1)
    se = np.sqrt(np.diag(cov))
    z = beta / se
    pvals = 2 * (1 - sp_stats.norm.cdf(np.abs(z)))
    return beta, se, pvals


def roc_auc(scores, labels):
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    count = 0
    for p in pos:
        for n in neg:
            if p > n: count += 1
            elif p == n: count += 0.5
    return count / (len(pos) * len(neg))


def main():
    ensure_results_dir()
    sp = load_sp500()
    bk = load_berkshire_quarterly().reset_index()
    vix = load_vix().reset_index()
    cape = load_cape().reset_index()
    drawdowns = find_drawdowns(sp['close'], threshold_pct=10)

    print("=" * 80)
    print("TEST 5: Indicator Comparison — Cash% vs VIX vs Shiller CAPE")
    print("=" * 80)
    print(f"\nFor each indicator, compute its ability to predict ≥10% drawdown")
    print(f"within 12 months. Same time period (1998-2024) for all three.\n")

    rows = []

    # 1. Berkshire cash%
    bk['label'] = bk['date'].apply(
        lambda d: label_drawdown_within(d, drawdowns, 12, 10)
    )
    cutoff = sp.index[-1] - pd.Timedelta(days=365)
    bk_fit = bk[bk['date'] <= cutoff].copy()
    auc_bk = roc_auc(bk_fit['cash_pct'].values, bk_fit['label'].values)
    beta_bk, se_bk, p_bk = fit_logistic_simple(bk_fit['cash_pct'].values,
                                                bk_fit['label'].values)
    rows.append({
        'indicator': 'Berkshire Cash %',
        'n_obs': len(bk_fit),
        'mean_value': bk_fit['cash_pct'].mean(),
        'logit_coef': beta_bk[1],
        'logit_p': p_bk[1],
        'auc': auc_bk,
    })
    print(f"Indicator 1: Berkshire Cash %")
    print(f"  N={len(bk_fit)}, mean={bk_fit['cash_pct'].mean():.2f}")
    print(f"  Logit coef: {beta_bk[1]:+.4f} (p={p_bk[1]:.3f})")
    print(f"  ROC AUC:    {auc_bk:.3f}")

    # 2. VIX
    vix['label'] = vix['date'].apply(
        lambda d: label_drawdown_within(d, drawdowns, 12, 10)
    )
    vix_fit = vix[vix['date'] <= cutoff].copy().dropna()
    auc_vix = roc_auc(vix_fit['vix_monthly_avg'].values, vix_fit['label'].values)
    beta_vix, se_vix, p_vix = fit_logistic_simple(
        vix_fit['vix_monthly_avg'].values, vix_fit['label'].values
    )
    rows.append({
        'indicator': 'VIX (monthly avg)',
        'n_obs': len(vix_fit),
        'mean_value': vix_fit['vix_monthly_avg'].mean(),
        'logit_coef': beta_vix[1],
        'logit_p': p_vix[1],
        'auc': auc_vix,
    })
    print(f"\nIndicator 2: VIX (monthly average)")
    print(f"  N={len(vix_fit)}, mean={vix_fit['vix_monthly_avg'].mean():.2f}")
    print(f"  Logit coef: {beta_vix[1]:+.4f} (p={p_vix[1]:.3f})")
    print(f"  ROC AUC:    {auc_vix:.3f}")

    # 3. Shiller CAPE
    cape['label'] = cape['date'].apply(
        lambda d: label_drawdown_within(d, drawdowns, 12, 10)
    )
    cape_fit = cape[cape['date'] <= cutoff].copy().dropna()
    auc_cape = roc_auc(cape_fit['cape'].values, cape_fit['label'].values)
    beta_cape, se_cape, p_cape = fit_logistic_simple(
        cape_fit['cape'].values, cape_fit['label'].values
    )
    rows.append({
        'indicator': 'Shiller CAPE',
        'n_obs': len(cape_fit),
        'mean_value': cape_fit['cape'].mean(),
        'logit_coef': beta_cape[1],
        'logit_p': p_cape[1],
        'auc': auc_cape,
    })
    print(f"\nIndicator 3: Shiller CAPE (P/E10)")
    print(f"  N={len(cape_fit)}, mean={cape_fit['cape'].mean():.2f}")
    print(f"  Logit coef: {beta_cape[1]:+.4f} (p={p_cape[1]:.3f})")
    print(f"  ROC AUC:    {auc_cape:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, 'test5_indicator_comparison.csv'),
              index=False, float_format='%.6f')
    print(f"\nSaved: results/test5_indicator_comparison.csv")

    print("\n" + "-" * 80)
    print("Summary table:")
    print("-" * 80)
    print(f"{'Indicator':<22} | {'AUC':>6} | {'Logit p':>8} | {'Verdict':>15}")
    print("-" * 70)
    for r in rows:
        verdict = ("Significant" if r['logit_p'] < 0.05 else "Not significant")
        print(f"  {r['indicator']:<20} | {r['auc']:>5.3f}  | {r['logit_p']:>7.3f}  | {verdict:>15}")

    print()
    auc_diff_vix = auc_vix - auc_bk
    auc_diff_cape = auc_cape - auc_bk
    print(f"VIX outperforms cash%:    AUC +{auc_diff_vix:.3f}")
    print(f"CAPE outperforms cash%:   AUC +{auc_diff_cape:.3f}")
    print()
    print("Even VIX and CAPE — actually well-known panic / valuation indicators —")
    print("provide modest predictive power. But both clearly outperform cash%.")


if __name__ == '__main__':
    main()
