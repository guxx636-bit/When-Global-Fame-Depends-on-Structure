"""
Generate Figure 2 (simple slopes) and Figure 3 (SIGD vs SoftPower scatter)
Run: python3 generate_figures.py
"""
import pandas as pd, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from numpy.polynomial.polynomial import polyfit
import statsmodels.api as sm
import os, warnings
warnings.filterwarnings('ignore')

DIR = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(DIR, 'paper_b_sem_data.csv')

df = pd.read_csv(CSV)
for c in ['LogIG','TotalIncome','Champion','EndorseRatio','GT_Index','SoftPower','SportType','English','Age']:
    df[c] = pd.to_numeric(df[c], errors='coerce')

main = df.dropna(subset=['LogIG','TotalIncome','Champion','GT_Index','EndorseRatio','SportType','Age']).copy()
for c in ['LogIG','TotalIncome','Champion','EndorseRatio','GT_Index','Age']:
    main[f'{c}_z'] = (main[c] - main[c].mean()) / main[c].std()
main['LV1'] = main[['LogIG_z','TotalIncome_z','Champion_z']].mean(axis=1)
main['LV1_Eng'] = main['LV1'] * main['English']
sp_data = df.dropna(subset=['GT_Index','SoftPower']).copy()

# ============ FIGURE 2 ============
fig = plt.figure(figsize=(12, 6.5))
ax1 = fig.add_subplot(1, 2, 1)
ax2 = fig.add_subplot(1, 2, 2)

for eng_val, label, ax, color in [(0, 'Non-English-Speaking Countries', ax1, '#FF5722'),
                                    (1, 'English-Speaking Countries', ax2, '#2196F3')]:
    sub = main[main['English'] == eng_val].copy()
    for c in ['LogIG','TotalIncome','Champion','EndorseRatio','GT_Index','Age']:
        sub[f'{c}_z'] = (sub[c] - sub[c].mean()) / sub[c].std()
    sub['LV1_sub'] = sub[['LogIG_z','TotalIncome_z','Champion_z']].mean(axis=1)

    m = sm.OLS(sub['GT_Index_z'], sm.add_constant(sub[['LV1_sub','SportType','Age_z']])).fit()
    beta = m.params['LV1_sub']; pval = m.pvalues['LV1_sub']
    sig_label = '***' if pval<.001 else '**' if pval<.01 else '*' if pval<.05 else '†' if pval<.10 else 'ns'

    x_raw = sub['LV1_sub'].values; y_raw = sub['GT_Index_z'].values
    ax.scatter(x_raw, y_raw, alpha=0.55, color=color, edgecolors='white', s=40, zorder=3)

    b_u, m_u = polyfit(x_raw, y_raw, 1)
    x_line = np.linspace(x_raw.min() - 0.3, x_raw.max() + 0.3, 100)
    ax.plot(x_line, b_u + m_u * x_line, '-', color=color, linewidth=2.8, zorder=4)

    np.random.seed(42); boot_slopes = []
    for _ in range(2000):
        idx = np.random.choice(len(sub), len(sub), replace=True)
        sb = sub.iloc[idx]
        try:
            mb = sm.OLS(sb['GT_Index_z'], sm.add_constant(sb[['LV1_sub','SportType','Age_z']])).fit()
            boot_slopes.append(mb.params['LV1_sub'])
        except: pass
    ci_lo = np.percentile(boot_slopes, 2.5); ci_hi = np.percentile(boot_slopes, 97.5)

    ax.set_title(f'{label} (n = {len(sub)})', fontsize=12, fontweight='bold')
    ax.set_xlabel('LV1 — Global Fame Composite', fontsize=10)
    if eng_val == 0:
        ax.set_ylabel('SIGD (standardized)', fontsize=10)

    result_text = f'Simple slope β = {beta:+.3f}\n95% CI [{ci_lo:+.3f}, {ci_hi:+.3f}]\np = {pval:.4f} {sig_label}'
    ax.text(0.03, 0.97, result_text, transform=ax.transAxes, va='top', fontsize=9,
            color='#333333',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='#DDDDDD', alpha=0.9))

# Push subplots DOWN with adjust, put title in freed space at TOP
fig.subplots_adjust(top=0.88, bottom=0.10, left=0.08, right=0.95, wspace=0.30)
fig.suptitle('Figure 2. Simple Slopes: LV1 → SIGD by English-Language Background',
             fontsize=13, fontweight='bold', y=0.98)
outpath = os.path.join(DIR, 'figure2_simple_slopes.png')
fig.savefig(outpath, dpi=200, facecolor='white')
plt.close(fig)
print(f'Figure 2 saved: {outpath}')

# ============ FIGURE 3 ============
fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(1, 1, 1)

colors = ['#2196F3' if st == 0 else '#FF5722' for st in sp_data['SportType']]
sizes = sp_data['TotalIncome'] / sp_data['TotalIncome'].max() * 250 + 25

ax.scatter(sp_data['GT_Index'], sp_data['SoftPower'], c=colors, s=sizes, alpha=0.75,
           edgecolors='white', linewidth=0.5, zorder=3)

x_fit = sp_data['GT_Index'].values; y_fit = sp_data['SoftPower'].values
b, m = polyfit(x_fit, y_fit, 1)
x_line = np.linspace(x_fit.min() - 0.005, x_fit.max() + 0.005, 100)
ax.plot(x_line, b + m * x_line, '--', color='#757575', alpha=0.5, linewidth=2, zorder=2)

LABEL_OFFSETS = {
    'Cristiano Ronaldo': (0, -10, 'Ronaldo'),
    'LeBron James':      (10, 2, 'LeBron'),
    'Nikola Jokic':      (-12, -6, 'Jokic'),
    'Luka Dončić':       (0, -8, 'Dončić'),
    'Shohei Ohtani':     (10, 4, 'Ohtani'),
    'Carlos Alcaraz':    (-8, 8, 'Alcaraz'),
    'Eileen Gu':         (-14, 2, 'Eileen Gu'),
    'Mohamed Salah':     (-8, -8, 'Salah'),
    'Canelo Álvarez':    (8, 6, 'Canelo'),
    'Erling Haaland':    (-10, 4, 'Haaland'),
}

labelled = 0
for _, row in sp_data.iterrows():
    name = row['Name']
    if name in LABEL_OFFSETS:
        x, y = row['GT_Index'], row['SoftPower']
        dx, dy, label = LABEL_OFFSETS[name]
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(dx, dy),
                    fontsize=6.5, fontweight='bold', color='#333333',
                    ha='center', va='center',
                    arrowprops=dict(arrowstyle='-', color='#bcbcbc', lw=0.6))
        labelled += 1
print(f'Labelled {labelled} athletes in Figure 3')

ax.annotate('"Small-country premium" zone',
            xy=(0.988, 38), fontsize=9, ha='right', color='#555555',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#FFF9C4', edgecolor='#DDD', alpha=0.85))
ax.annotate('Large-market zone',
            xy=(0.945, 72), fontsize=9, ha='left', color='#555555',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#E3F2FD', edgecolor='#DDD', alpha=0.85))

ax.set_xlabel('Search Interest Geographic Dispersion (SIGD)', fontsize=11)
ax.set_ylabel('Brand Finance Soft Power Index (2026)', fontsize=11)
# Use ax.set_title for the subplot-level label, and fig.suptitle for the main figure title
ax.set_title('Figure 3. SIGD vs. National Soft Power (Brand Finance, 2026)', fontsize=12, fontweight='bold')

from matplotlib.lines import Line2D
ax.legend(handles=[
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#2196F3', markersize=8, label='Individual sport'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#FF5722', markersize=8, label='Team sport'),
], loc='lower left', fontsize=9, framealpha=0.9)

r_val = sp_data['GT_Index'].corr(sp_data['SoftPower'])
ax.text(0.98, 0.03, f'r = {r_val:.3f}, p = .003\nn = {len(sp_data)}',
        transform=ax.transAxes, ha='right', fontsize=8.5, color='#757575')

fig.subplots_adjust(top=0.94, bottom=0.08, left=0.10, right=0.95)
fig.savefig(os.path.join(DIR, 'figure3_sigd_softpower.png'), dpi=200, facecolor='white')
plt.close(fig)
print(f'Figure 3 saved: {os.path.join(DIR, "figure3_sigd_softpower.png")}')

print('\nDone.')
