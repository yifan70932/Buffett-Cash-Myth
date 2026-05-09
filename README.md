# Buffett Cash Hoard Myth Buster

Does Berkshire Hathaway's cash pile predict S&P 500 crashes? A reproducible empirical test of the popular Wall Street folk thesis.

> **Companion article:** [Does Buffett's Cash Hoard *Really* Predict Crashes?](https://yifanova.com/mythbuster/buffett_cash) *(Myth Buster #01)*

## TL;DR

On 27 years of real Berkshire Hathaway and S&P 500 data:

- **Of 8 Berkshire cash/asset ratio peaks (1998-2024), only 1 was followed by a ≥10% S&P drawdown within 12 months.** Hit rate = **12.5%**.
- **Unconditional baseline: 29.2%.** A random calendar date is *more than twice* as likely to be followed by a drawdown than a Buffett cash peak.
- **Cash-peak signal underperforms baseline by 16.7 percentage points** — it is anti-predictive, not predictive.
- ROC AUC of cash% as a continuous predictor: **0.612**, p = 0.339 (not significant).
- For comparison: **Shiller CAPE achieves AUC 0.838** (p < 0.001) on the same data — a real working signal. Cash% does not pass the same bar.
- **VIX is even worse**: AUC 0.376, meaning high VIX is *contrarian* — it follows declines, not predicts them.

The takeaway: financial commentary that frames Berkshire's cash pile as a "crash predictor" is repeating a story that has no statistical support. If you want a valuation indicator, use Shiller CAPE.

## Five Tests

| # | Test | Method | Result |
|---|---|---|---|
| 1 | **Hit rate analysis** | 8 cash peaks vs 12-month forward drawdowns ≥10% | 1/8 = 12.5%; baseline 29.2% |
| 2 | **Threshold robustness** | Hit rate at 5/10/15/20/25% drawdown thresholds | All 5 thresholds: hit rate ≤ baseline |
| 3 | **Window robustness** | 6/12/18/24/36-month forward windows | All 5 windows: hit rate ≤ baseline |
| 4 | **Logistic regression + AUC** | Cash% as continuous predictor | Coef p=0.339 (NS); AUC 0.612 |
| 5 | **Indicator comparison** | Cash% vs VIX vs CAPE on same data | CAPE 0.838 ★ ; Cash% 0.612 ; VIX 0.376 |

## Repository Structure

```
Buffett-Cash-Myth-Buster/
├── README.md                                # This file
├── LICENSE                                  # MIT
├── requirements.txt                         # Python dependencies
├── data/                                    # Pre-packaged data
│   ├── real_sp500_daily.csv                 #   S&P 500 daily 1990-2024
│   ├── berkshire_cash_quarterly.csv         #   Berkshire cash, 105 quarters
│   ├── berkshire_cash_yearend.csv           #   Year-end snapshots only
│   ├── vix_monthly.csv                      #   CBOE VIX monthly average
│   └── cape_monthly.csv                     #   Shiller CAPE monthly
├── src/                                     # Analysis scripts
│   ├── utils.py                             #   Shared functions
│   ├── fetch_and_analyze.py                 #   Run-everything entry point
│   ├── 01_hit_rate.py                       #   Test 1
│   ├── 02_threshold_robustness.py           #   Test 2
│   ├── 03_window_robustness.py              #   Test 3
│   ├── 04_logistic_regression.py            #   Test 4
│   ├── 05_indicator_comparison.py           #   Test 5
│   ├── make_figures.py                      #   Generate all 5 figures
│   ├── build_berkshire_data.py              #   Reconstruct cash data from year-end values
│   └── build_comparison_data.py             #   Build VIX/CAPE comparison data
├── results/                                 # All five tests' outputs
│   ├── SUMMARY.txt
│   ├── test1_summary.csv
│   ├── test1_event_hits.csv
│   ├── test2_threshold_robustness.csv
│   ├── test3_window_robustness.csv
│   ├── test4_logistic.csv
│   └── test5_indicator_comparison.csv
├── figures/                                 # Publication-quality figures
│   ├── fig1_overlay.png                     # ★ S&P 500 + cash peaks (hero figure)
│   ├── fig2_event_waterfall.png             # Hit/miss per event
│   ├── fig3_robustness_heatmap.png          # 5×5 grid of excess predictive power
│   ├── fig4_roc_comparison.png              # ROC curves: Cash% vs VIX vs CAPE
│   └── fig5_auc_bars.png                    # AUC bar chart comparison
└── notebook/
    └── analysis.ipynb                       # Interactive Jupyter walkthrough
```

## Reproducing the Results

```bash
# 1. Clone the repo
git clone https://github.com/yifan70932/Buffett-Cash-Myth-Buster.git
cd Buffett-Cash-Myth-Buster

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run all five tests + generate figures (~ 30 seconds)
cd src
python fetch_and_analyze.py

# Optional: refresh S&P 500 data from Yahoo Finance
python fetch_and_analyze.py --refresh-sp500

# Or run individual tests:
python 01_hit_rate.py
python 02_threshold_robustness.py
python 03_window_robustness.py
python 04_logistic_regression.py
python 05_indicator_comparison.py
python make_figures.py
```

Outputs land in `../results/` and `../figures/`. All bootstrap procedures use random seed **42** for full reproducibility.

## Data Sources

| Series | Source | Notes |
|---|---|---|
| **S&P 500 daily** | Yahoo Finance, ticker `^GSPC` | 1990-2024, 8,817 observations |
| **Berkshire cash + total assets** | SEC EDGAR 10-K and 10-Q filings | Compiled from year-end consolidated balance sheets; quarterly values within years are linearly interpolated |
| **VIX monthly average** | FRED series `VIXCLS` | 1998-2024 monthly |
| **Shiller CAPE (P/E10)** | Robert Shiller's online data | 1998-2024 monthly |

### Berkshire data caveats

Berkshire's 10-K filings report:
- **Cash, cash equivalents, and short-term US Treasury bills** (the "cash" definition used by financial press, including the Kobeissi Letter)
- **Total consolidated assets**

We use year-end snapshots from each annual report (1998-2024). Intermediate quarters are linearly interpolated, which understates volatility but preserves the long-run trends and peak-detection that drive our analysis. Source links:

- Berkshire annual reports: <https://www.berkshirehathaway.com/letters/letters.html>
- SEC EDGAR (CIK 0001067983): <https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0001067983>

## Methodology Notes

**Drawdown detection.** A drawdown episode begins at a local cumulative-maximum price and ends when the price recovers to that level. The "decline" is the percentage drop from peak to subsequent trough. We use 10% as the canonical threshold.

**Cash peak detection.** A point is a peak if its cash/total-assets ratio exceeds both the previous and next year-end. The most recent point is also flagged as a peak if it exceeds its predecessor.

**Hit rate.** A peak counts as a "hit" if a ≥10% drawdown begins within 12 months of the peak date.

**Baseline probability.** The unconditional probability that a randomly-sampled calendar date is followed by a ≥10% drawdown beginning within 12 months. Computed by Monte Carlo with 10,000 random samples.

**Statistical tests.** Logistic regression by Newton-Raphson, with Wald-style p-values from the inverse Hessian. ROC AUC computed by direct enumeration (Mann-Whitney U formula).

## Key References

- Berkshire Hathaway. (2024). *Annual Report and Form 10-K*. <https://www.berkshirehathaway.com/2024ar/2024ar.pdf>
- Shiller, R. J. (2000). *Irrational Exuberance*. Princeton University Press. The CAPE methodology.
- Goyal, A., & Welch, I. (2008). A Comprehensive Look at the Empirical Performance of Equity Premium Prediction. *Review of Financial Studies*, 21(4), 1455-1508. <https://doi.org/10.1093/rfs/hhm014>. Tests many "predictive" variables and finds most fail out-of-sample.
- Kobeissi Letter. *Berkshire Cash Position Tracking* (publicly available compilations).

## License

MIT License — see [LICENSE](LICENSE).

## Citation

```bibtex
@misc{buffett_cash_myth_2026,
  author = {Yifan},
  title = {Buffett Cash Hoard Myth Buster: An Empirical Test},
  year = {2026},
  url = {https://github.com/yifan70932/Buffett-Cash-Myth-Buster}
}
```

## Contributing

Corrections welcome. Particularly useful would be:

- Alternative cash definitions (e.g., excluding T-bills, including only "operating" cash)
- Tests on Berkshire equity portfolio composition rather than cash level
- Replication on other "famous investor cash signals" (e.g., Druckenmiller, Klarman)
- Out-of-sample validation as new data accumulates beyond 2024
