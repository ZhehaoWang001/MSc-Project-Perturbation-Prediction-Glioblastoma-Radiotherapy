#!/usr/bin/env python3
"""Draw six aligned contrasts from the harmonised population benchmark."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np
import pandas as pd

MODELS = {
    'scgpt_noreg': ('scGPT · no MMD', '#739DB1'),
    'scgpt_mmd': ('scGPT · MMD 0.1', '#166582'),
    'scgpt_mmd_floor': ('scGPT · MMD 0.1, floored', '#4F7C8D'),
    'scgenept_noreg': ('scGenePT · no MMD', '#A59AC0'),
    'scgenept_mmd': ('scGenePT · MMD 0.1', '#71558C'),
    'seen_condition_mean': ('Train condition mean', '#56585C'),
    'train_mean_shift': ('Train mean shift', '#56585C'),
    'train_mean_shift_floor': ('Train mean shift, floored', '#56585C'),
    'train_condition_resample': ('Train condition resample', '#56585C'),
}
PANELS = (
    ('PCC-delta', 'Mean response correlation', 'Pearson r (higher is better)', 1., (.74, 1.005), [.75, .85, .95], False),
    ('MSE', 'Mean expression error', 'MSE (lower is better)', 1., (.00045, .023), [.0005, .001, .002, .005, .01, .02], True),
    ('E-distance', 'Joint population discrepancy', 'E-distance (lower is better)', 1., (.13, 18), [.2, .5, 1, 3, 10], True),
    ('Variance-retained-percent', 'Total gene variance', 'Percentage of observed', 1., (-5, 124), [0, 25, 50, 75, 100], False),
    ('pc20_variance_retained_percent', 'Variance along training PCs', 'Percentage of observed', 1., (-10, 255), [0, 50, 100, 150, 200, 250], False),
    ('negative_value_fraction', 'Negative outputs', 'Percentage of predicted values', 100., (-1.4, 36), [0, 5, 10, 15, 20, 25, 30, 35], False),
)


def plot(metrics, out):
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 7, 'axes.spines.right': False, 'axes.spines.top': False,
        'axes.spines.left': False, 'axes.linewidth': .7, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
    })
    data = pd.read_csv(metrics)
    data = data[data.model.isin(MODELS)].set_index(['model', 'condition'])
    assert len(data) == 2 * len(MODELS) and data.index.is_unique
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.5))
    fig.subplots_adjust(left=.228, right=.98, bottom=.14, top=.865, wspace=.27, hspace=.49)
    y = np.array([0, 1, 2, 3.4, 4.4, 5.8, 6.8, 7.8, 8.8])
    records = []
    for index, (ax, panel) in enumerate(zip(axes.flat, PANELS)):
        name, title, xlabel, scale, limits, ticks, log = panel
        if not (data[name] * scale).between(*limits).all():
            raise ValueError(f'Check plot limits for {name} before exporting')
        if log:
            assert np.all(data[name].to_numpy() > 0)
            ax.set_xscale('log')
        ax.set_xlim(limits)
        ax.set_ylim(y[-1] + .6, -.6)
        ax.set_yticks(y, [label for label, _ in MODELS.values()] if index % 3 == 0 else [''] * len(y))
        if index % 3 == 0:
            for tick, (_, color) in zip(ax.get_yticklabels(), MODELS.values()):
                tick.set_color(color)
        ax.tick_params(axis='y', length=0, pad=4)
        ax.tick_params(axis='x', labelsize=6.4, length=2, color='#8A8D91')
        ax.minorticks_off()
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'))
        ax.grid(axis='x', color='#EAEBED', linewidth=.5)
        ax.set_axisbelow(True)
        ax.spines['bottom'].set_color('#9B9EA2')
        for boundary in (2.7, 5.1):
            ax.axhline(boundary, linewidth=.55, color='#DADDE0')
        if name in ('Variance-retained-percent', 'pc20_variance_retained_percent'):
            ax.axvline(100, linestyle=(0, (2, 2)), linewidth=.8, color='#777C80', zorder=1)
        for (key, (label, color)), position in zip(MODELS.items(), y):
            early, late = (float(data.loc[(key, condition), name]) * scale for condition in ('IR-24h', 'IR-1week'))
            ax.plot([early, late], [position - .14, position + .14], color=color, alpha=.57, linewidth=.9, zorder=3)
            ax.scatter(early, position - .14, marker='o', s=15, color=color, linewidth=.6, zorder=4)
            ax.scatter(late, position + .14, marker='D', s=15, facecolor='white', edgecolor=color, linewidth=.8, zorder=4)
            records.extend(dict(panel=chr(97 + index), metric=name, model=key, label=label, condition=c, value=v)
                           for c, v in zip(('IR-24h', 'IR-1week'), (early, late)))
        ax.text(-.05, 1.10, chr(97 + index), transform=ax.transAxes, fontsize=9, fontweight='bold', ha='right', va='center')
        ax.text(0, 1.10, title, transform=ax.transAxes, fontsize=7.7, fontweight='bold', ha='left', va='center')
        ax.set_xlabel(xlabel, fontsize=6.8, labelpad=3)
    fig.text(.024, .973, 'Mean response and population heterogeneity diverge', fontsize=11.5, fontweight='bold', va='top')
    fig.text(.024, .930, 'Common set of 2,498 expression columns and 640 held-out treated cells', color='#44474C', fontsize=7.8, va='top')
    handles = [Line2D([0], [0], marker='o', color='none', markeredgecolor='#40464C', markerfacecolor='#40464C', markersize=3.5, label='IR 24 h'),
               Line2D([0], [0], marker='D', color='none', markeredgecolor='#40464C', markerfacecolor='white', markersize=3.5, label='IR 1 week')]
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.982, .954), frameon=False, ncol=2,
               fontsize=6.8, handletextpad=.25, columnspacing=.8, borderaxespad=0)
    fig.text(.024, .067, 'Observed test cells per timepoint  |  453 at 24 h, 187 at 1 week. scGenePT contributes five saved predictions per treated cell.', fontsize=6.6, color='#44474C')
    fig.text(.024, .039, 'Floored outputs are clipped at zero after prediction. The dashed line marks observed variance in d and e.', fontsize=6.6, color='#44474C')
    fig.savefig(out / 'common_model_evaluation.png', dpi=600, facecolor='white')
    pd.DataFrame(records).to_csv(out / 'common_model_evaluation_source_data.csv', index=False)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plot(args.metrics, args.out)
