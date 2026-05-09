"""
04_logistic_regression.py — Test 4: Logistic regression + ROC AUC.

Uses Berkshire's cash/total-assets ratio as a CONTINUOUS predictor (not just
peak/non-peak) to predict whether a ≥10% drawdown begins within 12 months.

Reports:
- Logistic regression coefficient (sign and significance)
- ROC AUC: probability that a randomly chosen "drawdown date" has higher
  cash_pct than a randomly chosen "no-drawdown date".

AUC = 0.5 means random, AUC = 1.0 perfect prediction.
A truly useful signal needs AUC ≥ 0.6.

Usage:
    python src/04_logistic_regression.py
"""

import os
import pandas as pd
import numpy as np
from scipy import stats as sp_stats

from utils import (
    load_sp500, load_berkshire_quarterly, find_drawdowns,
    RESULTS_DIR, ensure_results_dir
)


def label_drawdown_within(date, drawdowns, window_months=12, threshold_pct=10):
    """1 if a ≥threshold_pct drawdown begins within window_months of date."""
    window_end = date + pd.Timedelta(days=int(window_months * 30.44))
    relevant = drawdowns[
        (drawdowns['peak_date'] >= date) &
        (drawdowns['peak_date'] <= window_end) &
        (drawdowns['decline_pct'] <= -threshold_pct)
    ]
    return 1 if len(relevant) > 0 else 0


def fit_logistic(X, y):
    """Simple logistic regression by Newton-Raphson, no library required."""
    X = np.array(X, dtype=float)
    y = np.array(y, dtype=float)
    n = len(y)
    # Add intercept
    X1 = np.column_stack([np.ones(n), X])
    beta = np.zeros(X1.shape[1])

    for _ in range(50):
        eta = X1 @ beta
        p = 1 / (1 + np.exp(-eta))
        # Avoid extremes
        p = np.clip(p, 1e-9, 1 - 1e-9)
        # Gradient and Hessian
        grad = X1.T @ (y - p)
        W = np.diag(p * (1 - p))
        H = -X1.T @ W @ X1
        # Newton step
        try:
            delta = np.linalg.solve(H, -grad)
        except np.linalg.LinAlgError:
            break
        beta = beta + delta
        if np.linalg.norm(delta) < 1e-7:
            break

    # Compute SEs from inverse Hessian
    eta = X1 @ beta
    p = 1 / (1 + np.exp(-eta))
    p = np.clip(p, 1e-9, 1 - 1e-9)
    W = np.diag(p * (1 - p))
    cov = np.linalg.inv(X1.T @ W @ X1)
    se = np.sqrt(np.diag(cov))
    z = beta / se
    pvals = 2 * (1 - sp_stats.norm.cdf(np.abs(z)))

    return beta, se, z, pvals


def roc_auc(scores, labels):
    """Compute ROC AUC using Mann-Whitney U statistic."""
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    pos_scores = scores[labels == 1]
    neg_scores = scores[labels == 0]
    if len(pos_scores) == 0 or len(neg_scores) == 0:
        return np.nan
    # AUC = P(pos > neg)
    n_pos = len(pos_scores)
    n_neg = len(neg_scores)
    # Brute force for small N
    count = 0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                count += 1
            elif p == n:
                count += 0.5
    return count / (n_pos * n_neg)


def main():
    ensure_results_dir()
    sp = load_sp500()
    bk = load_berkshire_quarterly()
    drawdowns = find_drawdowns(sp['close'], threshold_pct=10)

    print("=" * 80)
    print("TEST 4: Logistic Regression — Continuous Cash% as Drawdown Predictor")
    print("=" * 80)

    # For each quarterly observation of Berkshire's cash%, label 1 if a ≥10%
    # drawdown began within 12 months
    bk = bk.reset_index()
    bk['drawdown_label'] = bk['date'].apply(
        lambda d: label_drawdown_within(d, drawdowns, 12, 10)
    )

    # Drop the last few rows that don't have 12 months of forward data
    cutoff = sp.index[-1] - pd.Timedelta(days=365)
    df_fit = bk[bk['date'] <= cutoff].copy()

    print(f"\nN quarterly observations:    {len(df_fit)}")
    print(f"N drawdowns within 12 months: {df_fit['drawdown_label'].sum()}")
    print(f"Base rate of 1's:             {df_fit['drawdown_label'].mean()*100:.1f}%")

    # Fit logistic regression
    X = df_fit[['cash_pct']].values
    y = df_fit['drawdown_label'].values
    beta, se, z, pvals = fit_logistic(X, y)

    print(f"\nLogistic regression: P(drawdown | cash_pct)")
    print(f"  Intercept: {beta[0]:+.4f}  (se {se[0]:.4f}, p={pvals[0]:.3f})")
    print(f"  cash_pct:  {beta[1]:+.4f}  (se {se[1]:.4f}, p={pvals[1]:.3f})")
    print()
    if pvals[1] < 0.05:
        sign = "POSITIVE" if beta[1] > 0 else "NEGATIVE"
        print(f"  → cash_pct coefficient is {sign} and statistically significant.")
    else:
        print(f"  → cash_pct coefficient is NOT statistically significant (p={pvals[1]:.3f}).")
        print(f"  → Cash level does not help predict subsequent drawdowns.")

    # ROC AUC
    auc = roc_auc(df_fit['cash_pct'].values, df_fit['drawdown_label'].values)

    print(f"\nROC AUC: {auc:.3f}")
    print(f"  (0.50 = random, 0.60+ = weak signal, 0.70+ = useful, 0.80+ = strong)")
    print()
    if auc < 0.55:
        print(f"  → AUC ≈ 0.5 means cash% has essentially no predictive ability.")
    elif auc < 0.6:
        print(f"  → AUC slightly above 0.5 — extremely weak signal at best.")
    else:
        print(f"  → AUC has some predictive value.")

    # Save
    summary = pd.DataFrame([{
        'n_obs': len(df_fit),
        'n_drawdown_labels': int(df_fit['drawdown_label'].sum()),
        'base_rate_pct': df_fit['drawdown_label'].mean() * 100,
        'logit_intercept': beta[0],
        'logit_intercept_se': se[0],
        'logit_intercept_p': pvals[0],
        'logit_cash_coef': beta[1],
        'logit_cash_se': se[1],
        'logit_cash_p': pvals[1],
        'roc_auc': auc,
    }])
    summary.to_csv(os.path.join(RESULTS_DIR, 'test4_logistic.csv'),
                   index=False, float_format='%.6f')
    print(f"\nSaved: results/test4_logistic.csv")


if __name__ == '__main__':
    main()
