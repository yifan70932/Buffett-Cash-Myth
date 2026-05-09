"""
make_figures.py — Generate all 5 publication-quality matplotlib figures.

Outputs:
    figures/fig1_overlay.png       — Two-panel: S&P + drawdowns + cash peaks
    figures/fig2_event_waterfall.png — Per-event hit/miss table
    figures/fig3_threshold_grid.png  — Threshold + window robustness heatmap
    figures/fig4_logistic.png        — Logistic curve + ROC
    figures/fig5_indicator_compare.png — AUC comparison: cash vs VIX vs CAPE

Usage:
    python src/make_figures.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

from utils import (
    load_sp500, load_berkshire_quarterly, load_berkshire_yearend,
    load_vix, load_cape, find_drawdowns, find_cash_peaks,
    is_drawdown_after, RESULTS_DIR
)

# Series-consistent palette
NAVY = '#1e3a5f'
GREEN = '#2d5a3d'
RED = '#8B2C2C'
GOLD = '#c9a961'
INK = '#0f172a'
INK_SOFT = '#2c3a4f'
INK_MUTED = '#64748b'
RULE = '#cbd5e1'
PAPER = '#ffffff'
PAPER_DEEP = '#f4f6f8'

mpl.rcParams['axes.spines.top'] = False
mpl.rcParams['axes.spines.right'] = False
mpl.rcParams['axes.edgecolor'] = INK
mpl.rcParams['axes.labelcolor'] = INK
mpl.rcParams['xtick.color'] = INK_MUTED
mpl.rcParams['ytick.color'] = INK_MUTED
mpl.rcParams['axes.grid'] = True
mpl.rcParams['grid.color'] = '#e5e9ef'
mpl.rcParams['grid.linewidth'] = 0.5
mpl.rcParams['axes.axisbelow'] = True

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'figures')
os.makedirs(OUT, exist_ok=True)


# ============================================================================
# FIGURE 1: The hero figure — S&P 500 with drawdowns and cash peaks overlaid
# ============================================================================

def figure1_overlay():
    """Two-panel: S&P 500 + drawdown shading + cash peaks marked.
    Lower panel: cash % time series with peaks marked."""
    print("[Figure 1] Two-panel overlay (the hero figure)...")

    sp = load_sp500()
    bk = load_berkshire_quarterly()
    bk_ye = load_berkshire_yearend().reset_index()
    drawdowns = find_drawdowns(sp['close'], threshold_pct=10)
    peaks = find_cash_peaks(bk_ye)

    # Filter to 1998+ (when Berkshire data is available)
    sp_post98 = sp[sp.index >= '1998-01-01']
    bk_post98 = bk[bk.index >= '1998-01-01']

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 9), dpi=130, sharex=True,
        gridspec_kw={'height_ratios': [2.4, 1], 'hspace': 0.08}
    )

    # ===== Upper panel: S&P 500 =====
    ax1.plot(sp_post98.index, sp_post98['close'], color=INK, linewidth=1.3, zorder=5)
    ax1.set_yscale('log')
    ax1.set_ylabel('S&P 500 (log scale)', fontsize=11)
    ax1.set_title('Berkshire cash peaks vs S&P 500 drawdowns, 1998–2024',
                  fontsize=14, color=INK, pad=15, loc='left')

    # Shade drawdown periods (peak to trough)
    drawdowns_post = drawdowns[drawdowns['peak_date'] >= '1998-01-01']
    for _, dd in drawdowns_post.iterrows():
        end = dd['trough_date']
        ax1.axvspan(dd['peak_date'], end, alpha=0.15, color=RED, zorder=1)
        # label major drawdowns
        if abs(dd['decline_pct']) >= 19:
            mid = dd['peak_date'] + (end - dd['peak_date']) / 2
            y_pos = sp_post98.loc[sp_post98.index <= end, 'close'].iloc[-1]
            ax1.annotate(
                f"{dd['decline_pct']:.0f}%",
                xy=(mid, y_pos), xytext=(0, -25),
                textcoords='offset points',
                fontsize=10, color=RED, fontweight='bold',
                ha='center', va='top',
                bbox=dict(boxstyle='round,pad=0.3', facecolor=PAPER,
                          edgecolor=RED, linewidth=0.8, alpha=0.85),
            )

    # Mark cash peaks with gold vertical lines
    for _, peak in peaks.iterrows():
        ax1.axvline(peak['date'], color=GOLD, linewidth=2, alpha=0.75, zorder=3)

    # Custom legend for upper panel
    legend_elements = [
        Line2D([0], [0], color=INK, linewidth=1.5, label='S&P 500'),
        Rectangle((0, 0), 1, 1, facecolor=RED, alpha=0.3, label='≥10% drawdown'),
        Line2D([0], [0], color=GOLD, linewidth=2, label='Berkshire cash peak'),
    ]
    ax1.legend(handles=legend_elements, loc='upper left', frameon=False,
               fontsize=10)

    # ===== Lower panel: Berkshire cash % =====
    ax2.plot(bk_post98.index, bk_post98['cash_pct'], color=NAVY, linewidth=2)
    ax2.fill_between(bk_post98.index, 0, bk_post98['cash_pct'],
                     alpha=0.12, color=NAVY)
    ax2.set_ylabel('Berkshire cash /\ntotal assets (%)', fontsize=11)
    ax2.set_xlabel('Year', fontsize=11)

    # Mark peaks on lower panel too
    for _, peak in peaks.iterrows():
        ax2.axvline(peak['date'], color=GOLD, linewidth=2, alpha=0.75)
        ax2.scatter([peak['date']], [peak['cash_pct']], color=GOLD, s=80,
                    edgecolor=INK, linewidth=1.2, zorder=10)
        ax2.annotate(
            f"{peak['cash_pct']:.0f}%",
            xy=(peak['date'], peak['cash_pct']),
            xytext=(0, 8), textcoords='offset points',
            fontsize=9, color=INK, fontweight='bold',
            ha='center'
        )

    # Annotation: explain what the figure shows
    ax2.text(
        0.02, 0.92,
        f'{len(peaks)} cash peaks · {len(drawdowns_post)} drawdowns ≥10%\n'
        f'Visually: gold lines and red shading rarely coincide.',
        transform=ax2.transAxes, fontsize=10, va='top',
        bbox=dict(boxstyle='round,pad=0.5', facecolor=PAPER,
                  edgecolor=RULE, linewidth=1)
    )

    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'fig1_overlay.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  saved fig1_overlay.png")


# ============================================================================
# FIGURE 2: Per-event waterfall / lollipop chart of hits and misses
# ============================================================================

def figure2_event_waterfall():
    """Lollipop chart: each cash peak as a vertical line, with hit/miss outcome."""
    print("[Figure 2] Per-event waterfall...")

    df = pd.read_csv(os.path.join(RESULTS_DIR, 'test1_event_hits.csv'))
    df['cash_peak_date'] = pd.to_datetime(df['cash_peak_date'])
    df = df.sort_values('cash_peak_date').reset_index(drop=True)

    # Parse subsequent_decline_pct (format: "-X.X%" or "—")
    def parse_decl(s):
        if s == '—' or pd.isna(s):
            return np.nan
        return float(s.replace('%', ''))
    df['decline_pct_num'] = df['subsequent_decline_pct'].apply(parse_decl)

    fig, ax = plt.subplots(figsize=(12, 6), dpi=130)

    # X positions
    x_pos = np.arange(len(df))
    bar_width = 0.55

    # Plot each event
    for i, row in df.iterrows():
        color = GREEN if row['hit_within_12mo'] else INK_MUTED
        # Cash% as the upward bar
        ax.bar(i, row['cash_pct'], width=bar_width, color=color, alpha=0.75,
               edgecolor=color, linewidth=1.5, zorder=3)
        # Annotation: cash $ amount
        ax.annotate(f"${row['cash_billion']:.0f}B",
                    xy=(i, row['cash_pct']),
                    xytext=(0, 6), textcoords='offset points',
                    fontsize=10, ha='center', color=INK, fontweight='bold')

        # Below the bar: hit/miss label
        if row['hit_within_12mo']:
            label = f"HIT\n{row['subsequent_decline_pct']}"
            color_label = GREEN
        else:
            label = "MISS"
            color_label = INK_MUTED
        ax.text(i, -2, label, ha='center', va='top', fontsize=10,
                color=color_label, fontweight='bold')

    ax.set_xticks(x_pos)
    ax.set_xticklabels([d.strftime('%Y') for d in df['cash_peak_date']],
                        fontsize=11)
    # Push the x-tick labels further down so they don't overlap with the
    # HIT/MISS annotations below the bars
    ax.tick_params(axis='x', length=0, pad=44)
    ax.set_ylabel('Berkshire cash / total assets (%)', fontsize=11)
    ax.set_title(f'Berkshire cash peaks: {df["hit_within_12mo"].sum()}/{len(df)} '
                 f'followed by ≥10% drawdown within 12 months',
                 fontsize=14, color=INK, pad=15, loc='left')

    # Reference line: baseline probability
    summary = pd.read_csv(os.path.join(RESULTS_DIR, 'test1_summary.csv'))
    baseline = summary['baseline_prob_pct'].iloc[0]
    hit_rate = summary['hit_rate_pct'].iloc[0]
    ax.text(
        0.98, 0.98,
        f'Hit rate:    {hit_rate:.1f}%\n'
        f'Baseline:    {baseline:.1f}%\n'
        f'Difference:  {hit_rate - baseline:+.1f} pp',
        transform=ax.transAxes, fontsize=11, ha='right', va='top',
        family='monospace',
        bbox=dict(boxstyle='round,pad=0.5', facecolor=PAPER,
                  edgecolor=RULE, linewidth=1)
    )

    ax.set_ylim(-7, max(df['cash_pct']) + 6)
    ax.set_xlim(-0.7, len(df) - 0.3)
    ax.spines['bottom'].set_position(('data', 0))

    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'fig2_event_waterfall.png'),
                dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  saved fig2_event_waterfall.png")


# ============================================================================
# FIGURE 3: Threshold + Window heatmap
# ============================================================================

def figure3_robustness_heatmap():
    """Heatmap: hit rate − baseline across thresholds and windows."""
    print("[Figure 3] Robustness heatmap...")

    sp = load_sp500()
    bk_ye = load_berkshire_yearend().reset_index()
    peaks = find_cash_peaks(bk_ye)

    from utils import baseline_drawdown_probability

    thresholds = [5, 10, 15, 20, 25]
    windows = [6, 12, 18, 24, 36]

    grid_excess = np.zeros((len(thresholds), len(windows)))
    grid_hits = np.zeros((len(thresholds), len(windows)))

    for i, thr in enumerate(thresholds):
        dd = find_drawdowns(sp['close'], threshold_pct=thr)
        for j, win in enumerate(windows):
            hits = sum(
                1 for _, p in peaks.iterrows()
                if is_drawdown_after(p['date'], dd,
                                     window_months=win, threshold_pct=thr)
            )
            hit_rate = hits / len(peaks) * 100
            base = baseline_drawdown_probability(
                sp['close'], dd, window_months=win,
                threshold_pct=thr, n_samples=2000
            ) * 100
            grid_excess[i, j] = hit_rate - base
            grid_hits[i, j] = hits

    fig, ax = plt.subplots(figsize=(10, 6.5), dpi=130)

    # Diverging colormap centered at 0
    from matplotlib.colors import LinearSegmentedColormap
    cmap_colors = [(0.55, 0.18, 0.18), (0.83, 0.45, 0.40),
                   (0.95, 0.95, 0.95),
                   (0.45, 0.65, 0.50), (0.18, 0.45, 0.27)]
    cmap = LinearSegmentedColormap.from_list('mb_div', cmap_colors, N=256)

    vmax = max(abs(grid_excess.min()), abs(grid_excess.max()))
    im = ax.imshow(grid_excess, cmap=cmap, aspect='auto',
                    vmin=-vmax, vmax=vmax,
                    origin='lower')

    # Annotate each cell
    for i in range(len(thresholds)):
        for j in range(len(windows)):
            text_color = INK if abs(grid_excess[i, j]) < vmax * 0.6 else PAPER
            ax.text(j, i, f"{grid_excess[i, j]:+.1f}",
                    ha='center', va='center', color=text_color,
                    fontsize=11, fontweight='bold')
            # also show hits
            ax.text(j, i - 0.28, f"({int(grid_hits[i, j])}/{len(peaks)})",
                    ha='center', va='center', color=text_color,
                    fontsize=9, alpha=0.85)

    ax.set_xticks(range(len(windows)))
    ax.set_xticklabels([f'{w} mo' for w in windows])
    ax.set_yticks(range(len(thresholds)))
    ax.set_yticklabels([f'≥{t}%' for t in thresholds])
    ax.set_xlabel('Forward window', fontsize=11)
    ax.set_ylabel('Drawdown threshold', fontsize=11)
    ax.set_title('Excess predictive power vs baseline (percentage points)\n'
                 'Cash-peak hit rate − unconditional probability',
                 fontsize=13, color=INK, pad=15, loc='left')
    ax.grid(False)

    cbar = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label('Excess predictive power (pp)', fontsize=11, color=INK)
    cbar.ax.tick_params(colors=INK_MUTED)

    # Caption
    ax.text(
        0, -1.6,
        f"In every cell, hit rate ≤ baseline. "
        f"Mean excess: {grid_excess.mean():+.1f} pp. "
        f"Max excess: {grid_excess.max():+.1f} pp.",
        fontsize=10, color=INK_SOFT, ha='left'
    )

    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'fig3_robustness_heatmap.png'),
                dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  saved fig3_robustness_heatmap.png")


# ============================================================================
# FIGURE 4: ROC curves comparison
# ============================================================================

def figure4_roc_comparison():
    """ROC curves: Cash% vs VIX vs CAPE."""
    print("[Figure 4] ROC comparison...")

    sp = load_sp500()
    bk = load_berkshire_quarterly().reset_index()
    vix = load_vix().reset_index()
    cape = load_cape().reset_index()
    drawdowns = find_drawdowns(sp['close'], threshold_pct=10)

    def label_within(d):
        we = d + pd.Timedelta(days=365)
        rel = drawdowns[
            (drawdowns['peak_date'] >= d) &
            (drawdowns['peak_date'] <= we) &
            (drawdowns['decline_pct'] <= -10)
        ]
        return 1 if len(rel) > 0 else 0

    def roc_curve(scores, labels):
        scores = np.asarray(scores)
        labels = np.asarray(labels)
        thresholds = np.unique(scores)[::-1]
        tpr_list, fpr_list = [0], [0]
        n_pos = (labels == 1).sum()
        n_neg = (labels == 0).sum()
        for t in thresholds:
            preds = (scores >= t).astype(int)
            tp = ((preds == 1) & (labels == 1)).sum()
            fp = ((preds == 1) & (labels == 0)).sum()
            tpr_list.append(tp / n_pos if n_pos > 0 else 0)
            fpr_list.append(fp / n_neg if n_neg > 0 else 0)
        tpr_list.append(1)
        fpr_list.append(1)
        return np.array(fpr_list), np.array(tpr_list)

    cutoff = sp.index[-1] - pd.Timedelta(days=365)

    bk['label'] = bk['date'].apply(label_within)
    vix['label'] = vix['date'].apply(label_within)
    cape['label'] = cape['date'].apply(label_within)
    bk_fit = bk[bk['date'] <= cutoff].copy().dropna()
    vix_fit = vix[vix['date'] <= cutoff].copy().dropna()
    cape_fit = cape[cape['date'] <= cutoff].copy().dropna()

    fpr_bk, tpr_bk = roc_curve(bk_fit['cash_pct'].values, bk_fit['label'].values)
    fpr_vix, tpr_vix = roc_curve(vix_fit['vix_monthly_avg'].values,
                                  vix_fit['label'].values)
    fpr_cape, tpr_cape = roc_curve(cape_fit['cape'].values, cape_fit['label'].values)

    # Read AUC from results
    summary = pd.read_csv(os.path.join(RESULTS_DIR, 'test5_indicator_comparison.csv'))
    auc_bk = summary[summary['indicator'] == 'Berkshire Cash %']['auc'].iloc[0]
    auc_vix = summary[summary['indicator'] == 'VIX (monthly avg)']['auc'].iloc[0]
    auc_cape = summary[summary['indicator'] == 'Shiller CAPE']['auc'].iloc[0]

    fig, ax = plt.subplots(figsize=(8.5, 8), dpi=130)
    ax.plot([0, 1], [0, 1], color=INK_MUTED, linestyle='--', linewidth=1,
            label=f'Random (AUC = 0.500)', alpha=0.7)
    ax.plot(fpr_cape, tpr_cape, color=GREEN, linewidth=2.5,
            label=f'Shiller CAPE  (AUC = {auc_cape:.3f})')
    ax.plot(fpr_bk, tpr_bk, color=NAVY, linewidth=2.5,
            label=f'Berkshire Cash %  (AUC = {auc_bk:.3f})')
    ax.plot(fpr_vix, tpr_vix, color=RED, linewidth=2.5,
            label=f'VIX  (AUC = {auc_vix:.3f})')

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect('equal')
    ax.set_xlabel('False positive rate', fontsize=11)
    ax.set_ylabel('True positive rate', fontsize=11)
    ax.set_title('ROC curves — predicting ≥10% drawdown within 12 months',
                 fontsize=13, color=INK, pad=15, loc='left')
    ax.legend(loc='lower right', frameon=True, fontsize=10,
              facecolor=PAPER, edgecolor=RULE)

    # Annotation
    ax.text(
        0.04, 0.96,
        'Of three candidate indicators:\n'
        f'• CAPE is the only useful one (AUC {auc_cape:.2f})\n'
        f'• Cash% has no signal (AUC ≈ {auc_bk:.2f})\n'
        f'• VIX is *contrarian* — high VIX\n  follows declines, not predicts them',
        transform=ax.transAxes, fontsize=10, va='top', ha='left',
        bbox=dict(boxstyle='round,pad=0.5', facecolor=PAPER,
                  edgecolor=RULE, linewidth=1)
    )

    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'fig4_roc_comparison.png'),
                dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  saved fig4_roc_comparison.png")


# ============================================================================
# FIGURE 5: AUC bar chart
# ============================================================================

def figure5_auc_bars():
    """Side-by-side comparison of AUC for the three indicators."""
    print("[Figure 5] AUC bars...")

    summary = pd.read_csv(os.path.join(RESULTS_DIR, 'test5_indicator_comparison.csv'))

    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=130)

    # Sort by AUC for visual ordering
    summary_sorted = summary.sort_values('auc')
    indicator_names = ['VIX', 'Cash %', 'CAPE']
    aucs = [
        summary[summary['indicator'] == 'VIX (monthly avg)']['auc'].iloc[0],
        summary[summary['indicator'] == 'Berkshire Cash %']['auc'].iloc[0],
        summary[summary['indicator'] == 'Shiller CAPE']['auc'].iloc[0],
    ]
    colors = [RED, NAVY, GREEN]

    y_pos = np.arange(len(indicator_names))
    ax.barh(y_pos, aucs, color=colors, alpha=0.85,
            edgecolor=[INK]*3, linewidth=1.5)

    # 0.5 reference line (random)
    ax.axvline(0.5, color=INK, linestyle='--', linewidth=1.5, alpha=0.7,
               zorder=10)
    ax.text(0.5, -0.55, 'random', fontsize=9,
            color=INK_MUTED, va='top', ha='center', style='italic')

    # Useful threshold (0.6+)
    ax.axvspan(0.6, 1.0, alpha=0.06, color=GREEN, zorder=0)
    ax.text(0.8, -0.35, 'useful range (AUC ≥ 0.6)',
            fontsize=9, color=GREEN, ha='center', style='italic')

    # Annotations on bars
    p_values = [
        summary[summary['indicator'] == 'VIX (monthly avg)']['logit_p'].iloc[0],
        summary[summary['indicator'] == 'Berkshire Cash %']['logit_p'].iloc[0],
        summary[summary['indicator'] == 'Shiller CAPE']['logit_p'].iloc[0],
    ]
    for i, (auc, p) in enumerate(zip(aucs, p_values)):
        sig = "*** p < 0.001" if p < 0.001 else f"p = {p:.3f}"
        ax.text(auc + 0.012, i,
                f"AUC = {auc:.3f}   ({sig})",
                fontsize=11, color=INK, va='center',
                fontweight='bold')

    ax.set_yticks(y_pos)
    ax.set_yticklabels(indicator_names, fontsize=12)
    ax.set_xlabel('Predictive power (ROC AUC)', fontsize=11)
    ax.set_xlim(0, 1.0)
    ax.set_title('Three candidate "panic indicators": only CAPE actually works',
                 fontsize=13, color=INK, pad=15, loc='left')

    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'fig5_auc_bars.png'),
                dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  saved fig5_auc_bars.png")


def main():
    figure1_overlay()
    figure2_event_waterfall()
    figure3_robustness_heatmap()
    figure4_roc_comparison()
    figure5_auc_bars()
    print(f"\nAll 5 figures generated in: {OUT}")
    for f in sorted(os.listdir(OUT)):
        sz = os.path.getsize(os.path.join(OUT, f)) // 1024
        print(f"  {f}  ({sz} KB)")


if __name__ == '__main__':
    main()
