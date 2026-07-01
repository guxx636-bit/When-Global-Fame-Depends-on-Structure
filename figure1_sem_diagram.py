"""
Figure 1: SEM Path Diagram
Run: python3 figure1_sem_diagram.py
Output: figure1_sem_diagram.png (in same folder)
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os

# Save to same directory as this script
DIR = os.path.dirname(os.path.abspath(__file__))

fig, ax = plt.subplots(figsize=(11, 7))
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis('off')

LV1_COLOR = '#D5E8F0'; MED_COLOR = '#E8EDF2'; SP_COLOR = '#F5E6D3'
MOD_COLOR = '#FFF2CC'; COV_COLOR = '#F0F0F0'; ARROW_COLOR = '#555555'
SIG_COLOR = '#CC0000'; NS_COLOR = '#888888'

def draw_box(ax, x, y, w, h, text_lines, color, fontsize=9, bold=False):
    rect = mpatches.FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle="round,pad=0.15",
                                     facecolor=color, edgecolor='#999999', linewidth=1.2)
    ax.add_patch(rect)
    weight = 'bold' if bold else 'normal'
    for i, line in enumerate(text_lines):
        fs = fontsize + (1 if i == 0 else 0)
        ax.text(x, y + (len(text_lines)-1)*0.22 - i*0.42, line, ha='center', va='center',
                fontsize=fs, fontweight=weight, color='#222222')

def draw_arrow(ax, x1, y1, x2, y2, label, color=ARROW_COLOR, lw=1.5, style='-', fontsize=8):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw, ls=style, shrinkA=3, shrinkB=3))
    mx, my = (x1+x2)/2, (y1+y2)/2
    dx, dy = x2-x1, y2-y1
    L = np.sqrt(dx**2 + dy**2)
    if L > 0:
        nx, ny = -dy/L, dx/L
        ax.text(mx + nx*0.35, my + ny*0.35, label, ha='center', va='center',
                fontsize=fontsize, color=color,
                bbox=dict(boxstyle='round,pad=0.1', facecolor='white', ec='none', alpha=0.85))

# Node layout
lv1_x, lv1_y = 5.0, 8.2
end_x, end_y = 7.3, 5.5
sig_x, sig_y = 2.7, 5.5
sp_x, sp_y  = 5.0, 2.5
eng_x, eng_y = 2.0, 7.0
int_x, int_y = 2.0, 6.2
cov_x, cov_y = 8.8, 8.2

draw_box(ax, lv1_x, lv1_y, 3.0, 1.5, ['LV1: Global Fame', 'LogIG · TotalIncome · Champion'], LV1_COLOR, bold=True)
draw_box(ax, end_x, end_y, 2.6, 1.0, ['EndorseRatio', '(Economic Spillover)'], MED_COLOR, bold=True)
draw_box(ax, sig_x, sig_y, 2.6, 1.0, ['SIGD', '(Inform. Spillover)'], MED_COLOR, bold=True)
draw_box(ax, sp_x, sp_y, 2.8, 1.0, ['National Soft Power', '(Brand Finance 2026)'], SP_COLOR, bold=True)
draw_box(ax, eng_x, eng_y, 1.8, 0.7, ['English (0/1)'], MOD_COLOR)
draw_box(ax, int_x, int_y, 1.8, 0.7, ['LV1 x English'], MOD_COLOR)
draw_box(ax, cov_x, cov_y, 2.0, 1.2, ['Covariates', 'SportType · Age'], COV_COLOR)

# Arrows with coefficients
draw_arrow(ax, lv1_x+0.8, lv1_y-0.7, end_x, end_y+0.5, 'beta = +0.22 (ns)', NS_COLOR, lw=1.2)
draw_arrow(ax, lv1_x-0.8, lv1_y-0.7, sig_x, sig_y+0.5, 'beta = +0.36 (ns)', NS_COLOR, lw=1.2)
draw_arrow(ax, eng_x+0.4, eng_y, sig_x-0.7, sig_y+0.5, 'beta = -0.29 (ns)', NS_COLOR, lw=0.8, style='--')
draw_arrow(ax, int_x+0.4, int_y, sig_x-0.9, sig_y+0.2, 'beta = +0.58 (p=.067)', SIG_COLOR, lw=1.8, style='-.')
draw_arrow(ax, end_x, end_y-0.5, sp_x+0.8, sp_y+0.5, 'beta = +0.15 (ns)', NS_COLOR, lw=1.2)
draw_arrow(ax, sig_x, sig_y-0.5, sp_x-0.8, sp_y+0.5, 'beta = -0.44 (p=.002)', SIG_COLOR, lw=2.0)
draw_arrow(ax, cov_x-0.5, cov_y-0.5, end_x+0.6, end_y+0.5, 'SportType***', ARROW_COLOR, lw=0.8, style=':', fontsize=7)
draw_arrow(ax, cov_x-0.8, cov_y-0.8, sig_x+0.8, sig_y+0.5, 'SportType*', ARROW_COLOR, lw=0.8, style=':', fontsize=7)

ax.text(0.98, 0.98, 'Significance: *** p<.001  ** p<.01  * p<.05  ns=not significant',
        transform=ax.transAxes, ha='right', va='top', fontsize=7.5, color='#666666')
ax.text(0.98, 0.93, 'Solid=direct;  Dashed=moderator;  Dotted=covariate',
        transform=ax.transAxes, ha='right', va='top', fontsize=7.5, color='#666666')
ax.text(0.5, -0.02, 'Figure 1. Parallel-mediator path model.\nSportType and Age entered as covariates in all equations.',
        transform=ax.transAxes, ha='center', va='top', fontsize=9, fontstyle='italic', color='#444444')

plt.tight_layout(pad=1.0)
out = os.path.join(DIR, 'figure1_sem_diagram.png')
fig.savefig(out, dpi=250, bbox_inches='tight', facecolor='white')
print(f'Figure 1 saved: {out}')
