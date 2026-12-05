#!/usr/bin/env python3
from __future__ import annotations

import hashlib
from pathlib import Path
import textwrap

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D

BASE = Path(__file__).resolve().parent
DATA = BASE / 'data'
FIGDIR = BASE / 'figures'
FIGDIR.mkdir(exist_ok=True)

ONE_COL = 3.5
TWO_COL = 7.16
FONT = 'DejaVu Sans'
TEXT = '#172033'
GRID = '#D7DEE8'
BLUE = '#0B5CAD'
GREEN = '#0F766E'
RED = '#B64040'
GOLD = '#B7791F'
GRAY = '#6B7280'
LIGHT_BLUE = '#8EC3F5'

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': [FONT, 'Arial', 'Helvetica', 'sans-serif'],
    'font.size': 8.0,
    'axes.labelsize': 8.0,
    'axes.titlesize': 8.5,
    'axes.linewidth': 0.9,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.edgecolor': TEXT,
    'axes.labelcolor': TEXT,
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
    'legend.fontsize': 7.5,
    'legend.frameon': False,
    'grid.color': GRID,
    'grid.linewidth': 0.55,
    'grid.alpha': 0.85,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'savefig.facecolor': 'white',
    'savefig.edgecolor': 'white',
    'svg.fonttype': 'none',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})


def save_all(fig: plt.Figure, stem: str):
    for ext in ['pdf', 'svg']:
        fig.savefig(FIGDIR / f'{stem}.{ext}')
    fig.savefig(FIGDIR / f'{stem}.png', dpi=600)
    fig.savefig(FIGDIR / f'{stem}.tiff', dpi=600)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def write_source_sha():
    lines = []
    for p in sorted(DATA.glob('*.csv')):
        lines.append(f'{sha256_file(p)}  data/{p.name}')
    (BASE / 'source_sha256.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def add_box(ax, xy, wh, text, fc='white', ec=TEXT, lw=1.0, boxstyle='round,pad=0.008,rounding_size=0.012', fontsize=8, weight='normal'):
    x, y = xy; w, h = wh
    patch = FancyBboxPatch((x, y), w, h, boxstyle=boxstyle, linewidth=lw, edgecolor=ec, facecolor=fc)
    ax.add_patch(patch)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fontsize, color=TEXT, weight=weight)
    return patch


def arrow(ax, p0, p1, color=TEXT, lw=1.0, style='-|>'):
    arr = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=10, linewidth=lw, color=color)
    ax.add_patch(arr)
    return arr


def fig1_study_design():
    df = pd.read_csv(DATA / 'fig1_flow.csv').set_index('stage')
    def cohort(key, title):
        r = df.loc[key]
        return f"{title}\n{int(r.participants)} participants\n{int(r.nights)} nights"
    fig = plt.figure(figsize=(TWO_COL, 3.65))
    ax = fig.add_axes([.035,.045,.93,.92]); ax.set_axis_off()
    ax.set_xlim(0,1); ax.set_ylim(0,1)
    ax.text(.01,.97,'(a) Cohort selection',weight='bold',va='top',fontsize=9)
    add_box(ax,(.015,.67),(.21,.20),cohort('released','Released'),fc='#F7FAFC')
    add_box(ax,(.29,.67),(.21,.20),cohort('eligible','Eligible'),fc='#F7FAFC')
    add_box(ax,(.59,.77),(.38,.15),cohort('main_at_least_4_nights','Main cohort (≥4 nights)'),fc='#EEF5FF',ec=BLUE,weight='bold')
    add_box(ax,(.59,.54),(.38,.15),cohort('at_least_5_nights','Subset with ≥5 nights'),fc='#F7FAFC',ec=GRAY)
    arrow(ax,(.235,.77),(.28,.77))
    arrow(ax,(.51,.77),(.58,.845))
    arrow(ax,(.78,.765),(.78,.695))
    ax.plot([.01,.99],[.49,.49],color=GRID,lw=.8)
    ax.text(.01,.465,'(b) Same within-participant design in both cohorts',weight='bold',va='top',fontsize=9)
    # Both early-night summaries are evaluated against the independent later-night target.
    add_box(ax,(.015,.255),(.27,.115),'Nights 1–3: Watch → W3',fc='#EEF5FF',ec=BLUE)
    add_box(ax,(.015,.075),(.27,.115),'Nights 1–3: EEG → E3',fc='#F4FBF9',ec=GREEN)
    add_box(ax,(.37,.155),(.26,.16),'Score W3 and E3\nagainst the same target',fc='white',weight='bold')
    add_box(ax,(.715,.155),(.26,.16),'Nights 4 onward\n(1 to 4 per person)\nEEG target only',fc='#FFF8EE',ec=GOLD,weight='bold')
    arrow(ax,(.295,.31),(.36,.265),color=BLUE)
    arrow(ax,(.295,.13),(.36,.205),color=GREEN)
    arrow(ax,(.705,.235),(.64,.235),color=TEXT)
    ax.text(.84,.085,'Not used in W3 or E3',ha='center',va='center',fontsize=7.5)
    save_all(fig,'Fig1_study_design'); plt.close(fig)


def fig2_forest():
    df = pd.read_csv(DATA / 'fig2_delta3.csv')
    fig = plt.figure(figsize=(TWO_COL,4.5))
    gs = fig.add_gridspec(1,3,left=.025,right=.98,top=.89,bottom=.14,wspace=.06,width_ratios=[2.65,2.75,1.55])
    labels, ax, numbers = [fig.add_subplot(gs[0,i]) for i in range(3)]
    rows=[]; groups=[]; pos=0; prev=None
    for _, r in df.iterrows():
        if r['group'] != prev:
            groups.append((pos,r['group'])); pos+=.8; prev=r['group']
        rows.append((pos,r)); pos+=1
    for a in (labels,ax,numbers):
        a.set_ylim(pos-.35,-.6)
        a.set_yticks([])
    labels.set_xlim(0,1); labels.axis('off')
    numbers.set_xlim(0,1); numbers.axis('off')
    for yy,g in groups:
        labels.text(0,yy,g,weight='bold',va='center',fontsize=8)
    ax.set_xlim(-25,50)
    ax.set_xticks([-20,-10,0,15,30,45])
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y',length=0)
    ax.set_xlabel('Δ3 (min)')
    ax.grid(True,axis='x',zorder=0)
    ax.axvline(0,color=GRAY,lw=.9,zorder=1)
    ax.axvline(15,color=RED,lw=1.2,ls='--',zorder=1)
    labels.text(0,1.04,'Analysis',transform=labels.transAxes,weight='bold',fontsize=8)
    numbers.text(.98,1.04,'Δ3 [95% CI] (min)',transform=numbers.transAxes,ha='right',weight='bold',fontsize=8)
    ax.text(15,1.015,'+15',transform=ax.get_xaxis_transform(),ha='center',va='bottom',color=RED,fontsize=7.5)
    for yy,r in rows:
        primary=r.source_analysis=='MAIN_41_M2'; conditional=r.source_analysis=='S3_DREEM_WINDOW'
        color=BLUE if primary else GRAY if conditional else TEXT
        marker='D' if primary else 's' if conditional else 'o'
        label=r.label.replace(' (reference-conditional)','\n(reference-conditional)')
        labels.text(.025,yy,label,va='center',fontsize=7.5,weight='bold' if primary else 'normal')
        labels.text(.99,yy,f"n={int(r.n)}",va='center',ha='right',fontsize=7.5)
        if primary:
            for a in (labels,ax,numbers): a.axhspan(yy-.43,yy+.43,color='#EEF5FF',zorder=-1)
        ax.errorbar(r.delta3,yy,xerr=[[r.delta3-r.ci_low],[r.ci_high-r.delta3]],fmt=marker,color=color,ms=5 if primary else 4,elinewidth=1.3,capsize=2.1,zorder=3)
        numbers.text(.98,yy,f'{r.delta3:.2f} [{r.ci_low:.2f}, {r.ci_high:.2f}]',ha='right',va='center',fontsize=7.5,weight='bold' if primary else 'normal')
    save_all(fig,'Fig2_delta3_forest'); plt.close(fig)


def fig3_bland_altman():
    df=pd.read_csv(DATA/'fig3_person.csv')
    lines=pd.read_csv(DATA/'fig3_lines.csv').set_index('line')['value_min']
    x=(df.W3_min+df.target_min)/2; y=df.W3_min-df.target_min
    fig,ax=plt.subplots(figsize=(ONE_COL,3.15))
    fig.subplots_adjust(left=.18,right=.97,bottom=.15,top=.78)
    ax.set_axisbelow(True)
    ax.scatter(x,y,s=17,facecolor='white',edgecolor=BLUE,linewidth=.8,zorder=4)
    ax.axhline(0,color=GRAY,lw=.8,ls=':',label='Zero')
    ax.axhline(lines['bias'],color=BLUE,lw=1.2,label=f"Bias: {lines['bias']:.1f} min")
    ax.axhline(lines['loa_lower'],color=TEXT,lw=1,ls='--',label=f"LoA: {lines['loa_lower']:.1f}, {lines['loa_upper']:.1f} min")
    ax.axhline(lines['loa_upper'],color=TEXT,lw=1,ls='--')
    ax.set_ylim(min(y.min(),lines['loa_lower'])-12,max(y.max(),lines['loa_upper'])+12)
    ax.set_xlabel('(W3 + target) / 2 (min)'); ax.set_ylabel('W3 − target (min)')
    ax.grid(True,axis='y')
    handles, labs=ax.get_legend_handles_labels()
    fig.legend(handles,labs,loc='upper left',bbox_to_anchor=(.15,.99),ncol=1,fontsize=7.5,handlelength=2.4,labelspacing=.28,borderaxespad=0)
    save_all(fig,'Fig3_bland_altman'); plt.close(fig)


def fig4_curve():
    df = pd.read_csv(DATA / 'fig4_curve.csv')
    # only k=1..8 by order requirement
    df = df[(df['k_nights'] >= 1) & (df['k_nights'] <= 8)].copy()
    x = df['k_nights'].to_numpy()

    fig, ax = plt.subplots(figsize=(ONE_COL, 3.25))
    fig.subplots_adjust(left=.16,right=.97,bottom=.15,top=.80)

    ax.fill_between(x, df['RMSE_W_ci_low'], df['RMSE_W_ci_high'], color=LIGHT_BLUE, alpha=0.35, linewidth=0.55, edgecolor=BLUE)
    ax.fill_between(x, df['RMSE_E_ci_low'], df['RMSE_E_ci_high'], color='#B9E3DA', alpha=0.55, linewidth=0.55, edgecolor=GREEN, linestyle='--')
    ax.fill_between(x, df['floor_ci_low'], df['floor_ci_high'], facecolor='none', edgecolor='#C8CCD2', hatch='//', linewidth=0.5, zorder=0)

    ax.plot(x, df['RMSE_W_min'], color=BLUE, marker='o', linestyle='-', linewidth=1.7, markersize=4.6, label='Watch RMSE')
    ax.plot(x, df['RMSE_E_min'], color=GREEN, marker='s', linestyle='--', linewidth=1.6, markersize=4.4, label='EEG RMSE')
    ax.plot(x, df['RMSE_watch_floor_min'], color=GRAY, marker='^', linestyle='-.', linewidth=1.4, markersize=4.4, label='Watch floor')

    ax.set_xticks(x)
    ax.set_xlabel('Number of nights (k)')
    ax.set_ylabel('RMSE (min)')
    ax.set_ylim(bottom=0)
    ax.grid(True, axis='y')
    fig.legend(*ax.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.52,.99),ncol=2,fontsize=7.5,handlelength=2.3)
    save_all(fig, 'Fig4_rmse_curve')
    plt.close(fig)


def figS1_replication():
    df = pd.read_csv(DATA / 'figS1_replication.csv')
    y = np.arange(len(df))[::-1]

    fig = plt.figure(figsize=(TWO_COL, 2.6), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.6, 1.0])
    ax1 = fig.add_subplot(gs[0,0])
    ax2 = fig.add_subplot(gs[0,1], sharey=ax1)

    for i, row in df.iterrows():
        yy = y[i]
        x = row['delta3']; lo=row['ci_low']; hi=row['ci_high']
        is_oracle = 'oracle' in row['label'].lower()
        color = GOLD if is_oracle else BLUE if 'BIDSleep' in row['label'] else RED
        marker = 's' if is_oracle else 'o'
        for ax in (ax1, ax2):
            ax.plot([lo, hi], [yy, yy], color=color, lw=1.6, zorder=2)
            ax.plot(x, yy, marker=marker, color=color, mec='white', mew=0.6, ms=5.5, linestyle='None', zorder=3)
    ax1.set_xlim(-25, 40)
    ax2.set_xlim(150, 290)
    ax1.axvline(0, color=GRAY, lw=1.0)
    ax1.axvline(15, color=RED, lw=1.0, linestyle='--')
    for ax in (ax1, ax2):
        ax.grid(True, axis='x', zorder=0)
        ax.set_xlabel('Δ3 (min)')
    ax1.set_yticks(y)
    ax1.set_yticklabels(df['label'])
    ax2.tick_params(axis='y', left=False, labelleft=False)
    ax1.set_ylim(-.45,2.45)

    # broken-axis marks
    d = 0.015
    kwargs = dict(transform=ax1.transAxes, color='k', clip_on=False, lw=1.0)
    ax1.plot((1-d, 1+d), (-d, +d), **kwargs)
    ax1.plot((1-d, 1+d), (1-d, 1+d), **kwargs)
    kwargs.update(transform=ax2.transAxes)
    ax2.plot((-d, +d), (-d, +d), **kwargs)
    ax2.plot((-d, +d), (1-d, 1+d), **kwargs)

    ax1.text(0.98, 1.02, '(a) −25 to 40 min', transform=ax1.transAxes, ha='right', va='bottom', fontsize=7.2)
    ax2.text(0.02, 1.02, '(b) 150 to 290 min', transform=ax2.transAxes, ha='left', va='bottom', fontsize=7.2)
    ax1.text(0.02, -0.28, 'Oracle window is post hoc and uses polysomnography.', transform=ax1.transAxes, ha='left', va='top', fontsize=7.0)
    save_all(fig, 'FigS1_replication_context')
    plt.close(fig)


def write_captions():
    txt = """# Figure captions

**Figure 1. Study design schematic.** The released data set contained 47 participants and 253 nights; 47 participants and 237 nights were eligible for analysis. The main cohort contained 41 participants with at least four nights (221 nights), and the at-least-5-night cohort contained 29 participants (173 nights). Nights 1–3 provide the watch summary (W3) and the EEG summary (E3). Nights 4 onward provide the EEG target. W3 and E3 are both scored against the same EEG target; a participant's target nights do not enter that participant's W3 or E3.

**Figure 2. Δ3 across the primary, sensitivity, and alternative-model analyses.** Points show Δ3 = MAE(watch) − MAE(EEG), and horizontal bars show the 95% interval for each analysis. The primary analysis is highlighted. The gradient-boosting analysis in the at-least-5-night cohort is reported in Table 2 and is not plotted. The Dreem-window analysis is labeled as reference-conditional. Negative Δ3 indicates lower watch error. The solid line denotes 0 min; the dashed line denotes the one-sided +15 min decision threshold (upper 95% limit below +15 min). n denotes participants.

**Figure 3. Participant-level agreement between W3 and the EEG target.** Each point represents one participant. The x-axis shows the mean of W3 and the EEG target, and the y-axis shows W3 − target. The bias and limits of agreement are drawn from the supplied line values; they were not recomputed.

**Figure 4. RMSE versus the number of nights.** Curves show model-based, exploratory RMSE for the watch and EEG summaries over k = 1–8 nights, with 95% bands. The watch floor is shown with its 95% interval. The floor is reported relative to the EEG reference. No participant had more than seven eligible nights, so k = 8 is a model extrapolation.

**Figure S1. Replication context for Δ3.** Δ3 values and 95% intervals are shown for BIDSleep M1, EESM19 wrist (prespecified), and EESM19 with an oracle window. A broken axis separates the ranges −25 to 40 min and 150 to 290 min. Negative Δ3 indicates lower watch error. The prespecified EESM19 analysis did not replicate. The oracle-window analysis is post hoc and uses polysomnography.
"""
    (BASE / 'captions.md').write_text(txt, encoding='utf-8')


def write_qa():
    txt = """# QA notes

## Skill QA summary
- Backend: Python only (matplotlib, pandas, numpy).
- Data source: the CSV files in `data/` only.
- Results: no new statistics, p-values, smoothing, or significance markers were added.
- Manual inspection: every rendered figure was reviewed for overlap and clipping after export.

## Figure sizes and font sizes
- Fig1_study_design: two-column; canvas 7.16 in × 3.65 in; smallest font 7.5 pt.
- Fig2_delta3_forest: two-column; canvas 7.16 in × 4.50 in; smallest font 7.5 pt.
- Fig3_bland_altman: one-column; canvas 3.50 in × 3.15 in; smallest font 7.5 pt.
- Fig4_rmse_curve: one-column; canvas 3.50 in × 3.25 in; smallest font 7.5 pt.
- FigS1_replication_context: two-column; canvas 7.16 in × 2.60 in; smallest font ≈ 7.0 pt.

## Revision
- Corrected Fig1 shared cohort flow, Fig2 full CI range and separated label/value columns, Fig3 annotation placement, and Fig4 legend/uncertainty presentation.
- SLEEP artwork specifications remain unverified. Sizes are adjustable constants; no IEEE compliance claim.

## Grayscale check
- Category identity does not rely on colour alone.
- Fig2 uses marker shape and highlight shading in addition to colour.
- Fig4 uses distinct line styles and marker shapes for all series.
- FigS1 uses panel separation and marker shape as well as colour.

## Export bundle
- Editable vector: PDF and SVG.
- Raster previews: PNG 600 dpi and TIFF 600 dpi.
- All figure text remains editable in SVG/PDF outputs.
"""
    (BASE / 'QA_notes.md').write_text(txt, encoding='utf-8')


def main():
    if not DATA.exists():
        raise FileNotFoundError('Missing data/ directory relative to make_figures.py')
    FIGDIR.mkdir(exist_ok=True)
    fig1_study_design()
    fig2_forest()
    fig3_bland_altman()
    fig4_curve()
    figS1_replication()
    write_source_sha()
    print('Rendered 5 figures to', FIGDIR)


if __name__ == '__main__':
    main()
