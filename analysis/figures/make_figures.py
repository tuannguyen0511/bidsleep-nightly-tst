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
    ax.text(.01,.465,'(b) Within-participant design',weight='bold',va='top',fontsize=9)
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
    fig = plt.figure(figsize=(TWO_COL,8.7))
    gs = fig.add_gridspec(1,3,left=.025,right=.98,top=.92,bottom=.10,wspace=.06,width_ratios=[2.65,2.75,1.55])
    labels, ax, numbers = [fig.add_subplot(gs[0,i]) for i in range(3)]
    panel_of={'Primary':'(a) Prespecified analyses','Sensitivity':'(a) Prespecified analyses',
              'Prespecified exploratory':'(a) Prespecified analyses',
              'Alternative classifiers':'(b) Post hoc analyses',
              'Night selection and spacing':'(b) Post hoc analyses',
              'Sleep-window handling':'(b) Post hoc analyses'}
    rows=[]; groups=[]; panels=[]; pos=0; prev=None; prev_panel=None
    for _, r in df.iterrows():
        if panel_of[r['group']] != prev_panel:
            if prev_panel is not None: pos+=.5
            panels.append((pos,panel_of[r['group']])); pos+=1.0; prev_panel=panel_of[r['group']]
        if r['group'] != prev:
            groups.append((pos,r['group'])); pos+=.8; prev=r['group']
        rows.append((pos,r)); pos+=1
    for a in (labels,ax,numbers):
        a.set_ylim(pos-.35,-.6)
        a.set_yticks([])
    labels.set_xlim(0,1); labels.axis('off')
    numbers.set_xlim(0,1); numbers.axis('off')
    for i,(yy,p) in enumerate(panels):
        labels.text(0,yy,p,weight='bold',va='center',fontsize=8.5,color=TEXT)
        if i>0:
            for a in (labels,ax,numbers):
                a.axhline(yy-.75,color=GRAY,lw=.8,zorder=0,clip_on=False)
    for yy,g in groups:
        labels.text(.012,yy,g,style='italic',va='center',fontsize=7.8)
    ax.set_xlim(-48,50)
    ax.set_xticks([-45,-30,-15,0,15,30,45])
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
        primary=r.source_analysis=='MAIN_41_M2'; bold=primary; conditional=r.source_analysis=='S3_DREEM_WINDOW'
        color, marker, face = {'Primary': (BLUE, 'D', BLUE), 'Sensitivity': (TEXT, 'o', TEXT),
                               'Prespecified exploratory': (GREEN, '^', GREEN),
                               'Alternative classifiers': (GOLD, 's', 'white'),
                               'Night selection and spacing': (RED, 'v', 'white'),
                               'Sleep-window handling': (RED, 'o', 'white')}[r['group']]
        if conditional: color = face = GRAY
        label=r.label.replace(' (reference-conditional)','\n(reference-conditional)')
        labels.text(.025,yy,label,va='center',fontsize=7.5,weight='bold' if bold else 'normal')
        labels.text(.99,yy,f"n={int(r.n)}",va='center',ha='right',fontsize=7.5)
        if primary:
            for a in (labels,ax,numbers): a.axhspan(yy-.43,yy+.43,color='#EEF5FF',zorder=-1)
        if r.source_analysis=='R5B_G2_WITHIN7':
            for a in (labels,ax,numbers): a.axhspan(yy-.43,yy+.43,color='#FBEDEC',zorder=-1)
        ax.errorbar(r.delta3,yy,xerr=[[r.delta3-r.ci_low],[r.ci_high-r.delta3]],fmt=marker,color=color,mfc=face,ms=5 if primary else 4.5,elinewidth=1.3,capsize=2.1,zorder=3)
        numbers.text(.98,yy,f'{r.delta3:.1f} [{r.ci_low:.1f}, {r.ci_high:.1f}]'.replace('-','\u2212'),ha='right',va='center',fontsize=7.5,weight='bold' if bold else 'normal')
    save_all(fig,'Fig2_delta3_forest'); plt.close(fig)


def fig3_bland_altman():
    df=pd.read_csv(DATA/'fig3_person.csv')
    fig,axes=plt.subplots(1,2,figsize=(TWO_COL*.86,3.15),sharex=True,sharey=True)
    fig.subplots_adjust(left=.09,right=.985,bottom=.14,top=.82,wspace=.08)
    panels=[('W3_min','W3','(a) Watch, nights 1 to 3',BLUE,'o'),('E3_min','E3','(b) EEG, nights 1 to 3',GREEN,'s')]
    for ax,(col,name,title,color,marker) in zip(axes,panels):
        x=(df[col]+df.target_min)/2; y=df[col]-df.target_min
        bias=y.mean(); half=1.96*y.std(ddof=1)
        ax.set_axisbelow(True); ax.grid(True,axis='y')
        ax.scatter(x,y,s=17,marker=marker,facecolor='white',edgecolor=color,linewidth=.8,zorder=4)
        ax.axhline(0,color=GRAY,lw=.8,ls=':')
        ax.axhline(bias,color=color,lw=1.2)
        for v in (bias-half,bias+half): ax.axhline(v,color=TEXT,lw=1,ls='--')
        ax.set_title(f'{title}\nmean difference {bias:.1f} min\nlimits {bias-half:.1f} to {bias+half:.1f} min'.replace('-','\u2212'),loc='left',fontsize=7.8)
        ax.set_xlabel(f'({name} + target) / 2 (min)')
    axes[0].set_ylabel('Estimate − target (min)')
    save_all(fig,'Fig3_bland_altman'); plt.close(fig)

def fig4_curve():
    df = pd.read_csv(DATA / 'fig4_curve.csv')
    # no participant had more than seven eligible nights
    df = df[(df['k_nights'] >= 1) & (df['k_nights'] <= 7)].copy()
    x = df['k_nights'].to_numpy()

    fig, ax = plt.subplots(figsize=(ONE_COL, 3.25))
    fig.subplots_adjust(left=.16,right=.97,bottom=.15,top=.80)

    ax.fill_between(x, df['RMSE_W_ci_low'], df['RMSE_W_ci_high'], color=LIGHT_BLUE, alpha=0.35, linewidth=0.55, edgecolor=BLUE)
    ax.fill_between(x, df['RMSE_E_ci_low'], df['RMSE_E_ci_high'], color='#B9E3DA', alpha=0.55, linewidth=0.55, edgecolor=GREEN, linestyle='--')

    ax.plot(x, df['RMSE_W_min'], color=BLUE, marker='o', linestyle='-', linewidth=1.7, markersize=4.6, label='Watch RMSE')
    ax.plot(x, df['RMSE_E_min'], color=GREEN, marker='s', linestyle='--', linewidth=1.6, markersize=4.4, label='EEG RMSE')
    ax.plot(x, df['RMSE_watch_floor_min'], color=GRAY, marker='^', linestyle='-.', linewidth=1.4, markersize=4.4, label='Watch floor')
    row = df.iloc[0]
    ax.errorbar(7.45, row['RMSE_watch_floor_min'],
                yerr=[[row['RMSE_watch_floor_min'] - row['floor_ci_low']], [row['floor_ci_high'] - row['RMSE_watch_floor_min']]],
                fmt='none', ecolor=GRAY, elinewidth=1.1, capsize=2.5, label='Floor 95% interval')

    ax.set_xticks(x)
    ax.set_xlim(.7, 7.7)
    ax.set_xlabel('Number of nights (k)')
    ax.set_ylabel('RMSE (min)')
    ax.set_ylim(bottom=0)
    ax.grid(True, axis='y')
    fig.legend(*ax.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.52,.99),ncol=2,fontsize=7.5,handlelength=2.3)
    save_all(fig, 'Fig4_rmse_curve')
    plt.close(fig)

def fig4_mae_estimates():
    df = pd.read_csv(DATA / 'fig4_mae_estimates.csv')
    order = ['W3', 'E3', 'NULL_target_mean', 'NULL_nights123_mean', 'NULL_allnights_mean', 'LENGTH_motion', 'LENGTH_last', 'W3_shrunk', 'E3_shrunk', 'W3_calibrated', 'E3_calibrated']
    style = {'W3': (BLUE, 'o', BLUE), 'E3': (GREEN, 's', GREEN),
             'NULL_target_mean': (GRAY, 'D', GRAY), 'NULL_allnights_mean': (GRAY, 'D', 'white'),
             'NULL_nights123_mean': (GRAY, 'D', 'white'), 'LENGTH_motion': (GOLD, 'v', GOLD), 'LENGTH_last': (GOLD, 'v', 'white'),
             'W3_shrunk': (BLUE, 'o', 'white'), 'E3_shrunk': (GREEN, 's', 'white'),
             'W3_calibrated': (BLUE, '^', 'white'), 'E3_calibrated': (GREEN, '^', 'white')}
    panels = [('main_41', '(a) All participants'), ('ge6_eligible_nights', '(b) ≥3 target nights')]
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL*.86, 3.7), sharey=True)
    fig.subplots_adjust(left=.29, right=.985, bottom=.13, top=.9, wspace=.08)
    y = np.arange(len(order))
    for ax, (cohort, title) in zip(axes, panels):
        d = df[df.cohort == cohort].set_index('key').reindex(order)
        n = int(d['n'].iloc[0])
        const = d.loc['NULL_target_mean', 'mae']
        ax.axvline(const, color=GRAY, lw=.9, ls=':', zorder=1)
        for yy, (key, r) in zip(y, d.iterrows()):
            if np.isnan(r.mae):
                ax.text(36, yy, 'not computed', color=GRAY, fontsize=7, va='center')
                continue
            c, m, f = style[key]
            ax.errorbar(r.mae, yy, xerr=[[r.mae - r.ci_low], [r.ci_high - r.mae]], fmt=m, color=c, mfc=f,
                        ms=4.8, elinewidth=1.2, capsize=2, zorder=3)
        ax.set_title(f'{title} (n = {n})', loc='left', fontsize=8)
        ax.set_xlabel('Mean absolute error (min)')
        ax.grid(True, axis='x', zorder=0)
        ax.set_xlim(10, 80)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(df[df.cohort == 'main_41'].set_index('key').loc[order, 'label'])
    axes[0].set_ylim(len(order) - .4, -.6)
    save_all(fig, 'Fig4_mae_estimates'); plt.close(fig)


def fig5_error_model():
    c = pd.read_csv(DATA / 'fig5a_curves.csv'); o = pd.read_csv(DATA / 'fig5a_observed.csv').iloc[0]
    b = pd.read_csv(DATA / 'fig5b_contrasts.csv')
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(TWO_COL, 4.5), gridspec_kw={'width_ratios': [1, 1.02]})
    fig.subplots_adjust(left=.075, right=.985, bottom=.27, top=.93, wspace=.78)
    for (rho, g), col, mk in zip(c[c.quantity == 'E_k/constant'].groupby('rho'), [RED, BLUE, GREEN, GOLD], 'osD^'):
        a1.plot(g.k, g.estimate, color=col, marker=mk, ms=3.5, lw=1.4, label=f'ρ = {rho:g}')
        h = c[(c.quantity == 'shrunk_E_k/constant') & (c.rho == rho)]
        a1.plot(h.k, h.estimate, color=col, ls='--', lw=1.0)
    a1.axhline(1, color=GRAY, lw=.9)
    a1.errorbar(o.k, o.estimate, yerr=[[o.estimate - o.lo], [o.hi - o.estimate]], fmt='*', color=TEXT, ms=8, elinewidth=1, capsize=2.5, zorder=5, label='Observed, BIDSleep')
    a1.plot(o.k, o.predicted_with_trend, marker='P', color='white', mec=TEXT, mew=1, ms=7, ls='none', zorder=6, label='Predicted with trend, BIDSleep')
    a1.set_xticks([1, 2, 3, 5, 7, 10, 14]); a1.set_ylim(.5, 1.85)
    a1.set_xlabel('Number of nights averaged (k)'); a1.set_ylabel('Expected error relative to constant')
    a1.legend(loc='upper center', bbox_to_anchor=(.5, -.2), ncol=2, fontsize=7.5, columnspacing=1.2); a1.grid(True, axis='y')
    a1.set_title('(a) Expected error', loc='left')
    y = np.arange(len(b))
    a2.axvline(0, color=GRAY, lw=.9)
    for yy, r in zip(y, b.itertuples()):
        a2.errorbar(r.predicted, yy, xerr=[[r.predicted - r.lo], [r.hi - r.predicted]], fmt='o', mfc='white', color=BLUE, ms=4.5, elinewidth=1.2, capsize=2, zorder=3)
        a2.plot(r.observed, yy, marker='X', color=RED if r.miss else TEXT, ms=6, ls='none', zorder=4)
    a2.set_yticks(y); a2.set_yticklabels(b.label, fontsize=7.5); a2.set_ylim(len(b) - .4, -.6)
    a2.set_xlabel('Difference in mean absolute error (min)'); a2.grid(True, axis='x')
    a2.set_title('(b) Predicted and observed contrasts', loc='left')
    a2.legend([Line2D([], [], marker='o', color=BLUE, mfc='white', ms=4.5), Line2D([], [], marker='X', color=TEXT, ls='none', ms=6)], ['Predicted', 'Observed'], loc='lower center', bbox_to_anchor=(.5, -.27), ncol=2, fontsize=7.5)
    save_all(fig, 'Fig5_error_model'); plt.close(fig)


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


def main():
    if not DATA.exists():
        raise FileNotFoundError('Missing data/ directory relative to make_figures.py')
    FIGDIR.mkdir(exist_ok=True)
    fig1_study_design()
    fig2_forest()
    if (DATA/'fig3_person.csv').exists():
        fig3_bland_altman()
    else:
        print('Figure 3 skipped: it needs per-participant values, which are not distributed')
    fig4_curve()
    fig4_mae_estimates()
    fig5_error_model()
    figS1_replication()
    write_source_sha()
    print('Figures written to', FIGDIR)


if __name__ == '__main__':
    main()
