import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from scipy.stats import mannwhitneyu

DATA = '../data'
OUT = 'out'
FIG = os.path.join(sys.argv[1] if len(sys.argv) > 1 else 'paper', 'figures')
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
rng = np.random.default_rng(0)

INK, INK2, MUTED, GRID = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df'
BOARD_COL = {'3x3': '#2a78d6', '3x4': '#1baf7a', '4x4': '#eb6834'}
NAMES = {'benchmark': 'benchmark weights', 'empty_only': 'empty cells only',
         'no_empty': 'no empty-cell term', 'equal': 'equal weights'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.edgecolor': MUTED,
                     'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.linewidth': 0.8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
                     'legend.frameon': False, 'figure.facecolor': 'white', 'savefig.facecolor': 'white',
                     'axes.titlesize': 9, 'axes.titleweight': 'bold', 'axes.titlecolor': INK})

hw = pd.read_csv(f'{DATA}/followup/heuristic_weights.csv')
bench = pd.concat([pd.read_csv(f'{DATA}/objective{o}_results.csv.gz').assign(objective=o) for o in (1, 2)])
bench = bench[bench.solver.isin(['greedy'] + [f'expectimax_d{k}' for k in range(2, 8)])]
bench['depth'] = bench.solver.map(lambda s: 1 if s == 'greedy' else int(s.split('_d')[1]))

check = hw[hw.weights == 'default'].merge(bench, on=['objective', 'board', 'depth', 'seed'], suffixes=('', '_b'))
same = ((check.score == check.score_b) & (check.moves == check.moves_b)).sum()
print(f'default weights vs benchmark: {same} of {len(check)} games identical')

runs = hw[hw.weights != 'default'][['objective', 'weights', 'board', 'depth', 'seed', 'score']]
for (o, b), g in runs.groupby(['objective', 'board']):
    seeds = set(g.seed)
    ref = bench[(bench.objective == o) & (bench.board == b) & bench.seed.isin(seeds)
                & (bench.depth <= g.depth.max())]
    runs = pd.concat([runs, ref.assign(weights='benchmark')[runs.columns]])

rows = []
for key, g in runs.groupby(['objective', 'weights', 'board', 'depth']):
    s = g.score.to_numpy()
    boot = [rng.choice(s, len(s)).mean() for _ in range(1000)]
    rows.append(dict(zip(['objective', 'weights', 'board', 'depth'], key), n=len(s), mean=s.mean(),
                     ci_lo=np.percentile(boot, 2.5), ci_hi=np.percentile(boot, 97.5), median=np.median(s)))
summary = pd.DataFrame(rows)
summary.to_csv(f'{OUT}/heuristic_weights_summary.csv', index=False)

steps = []
for (o, w, b), g in runs.groupby(['objective', 'weights', 'board']):
    by = {k: x.score.to_numpy() for k, x in g.groupby('depth')}
    for k in sorted(by)[:-1]:
        a, c = by[k], by[k + 1]
        u = mannwhitneyu(c, a)
        r = 2 * u.statistic / (len(a) * len(c)) - 1
        pct = (c.mean() / a.mean() - 1) * 100
        steps.append({'objective': o, 'weights': w, 'board': b, 'from': k, 'to': k + 1,
                      'step': 'odd->even (spawn layer)' if k % 2 else 'even->odd (player move)',
                      'pct_change': pct, 'improvement_pct': pct if o == 1 else -pct, 'r': r, 'p': u.pvalue})
steps = pd.DataFrame(steps)
steps.to_csv(f'{OUT}/heuristic_weights_steps.csv', index=False)

pd.set_option('display.width', 200)
print('\nImprovement per depth step (%, positive = better for that objective), median over boards and steps')
print(steps.pivot_table(index=['objective', 'weights'], columns='step', values='improvement_pct',
                        aggfunc='median').round(1).to_string())
print('\nMedian |r| per step type')
print(steps.assign(abs_r=steps.r.abs()).pivot_table(index=['objective', 'weights'], columns='step',
                                                    values='abs_r', aggfunc='median').round(3).to_string())
print('\nEvery step')
print(steps.round(3).to_string(index=False))

cols = ['benchmark', 'empty_only', 'no_empty', 'equal']
fig, axes = plt.subplots(2, 4, figsize=(7.4, 4.4), sharex=True)
for i, o in enumerate((1, 2)):
    for j, w in enumerate(cols):
        ax = axes[i, j]
        for k in (1, 3, 5, 7):
            ax.axvspan(k - 0.5, k + 1.5, color='#f3f2ee' if k % 4 == 1 else 'white', zorder=0)
        for b, g in summary[(summary.objective == o) & (summary.weights == w)].groupby('board'):
            g = g.sort_values('depth')
            base = g[g.depth == 1]['mean'].iloc[0]
            ax.plot(g.depth, g['mean'] / base, color=BOARD_COL[b], marker='o', ms=2.8, lw=1.1,
                    label=b.replace('x', '×'))
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}×'))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(labelsize=6.8)
        ax.set_xticks(range(1, 8))
        ax.set_xlim(0.5, 7.5)
        if i == 0:
            ax.set_title(NAMES[w], loc='left', fontsize=8)
        if j == 0:
            ax.set_ylabel(('Objective 1: maximise' if o == 1 else 'Objective 2: minimise') + '\nscore ÷ greedy',
                          fontsize=7.5)
        if i == 1:
            ax.set_xlabel('search depth', fontsize=7.5)
axes[0, 0].legend(fontsize=6.5, loc='upper left')
fig.text(0.01, -0.02, 'Expectimax with four heuristic weight sets; depth 1 = greedy. Each band (alternately shaded) groups '
         'depths that plan the same number of player moves. Objective 2: lower is better.', fontsize=6.8, color=INK2)
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'fig6_heuristic_weights.png'), dpi=300, bbox_inches='tight')
print('saved', os.path.join(FIG, 'fig6_heuristic_weights.png'))
