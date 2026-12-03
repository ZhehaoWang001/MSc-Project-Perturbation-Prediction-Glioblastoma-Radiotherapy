"""Separate acute and one-week attention results for current MMD-selected models.

Figure contract
Claim: attention responses differ by time point and model; scGPT shows reduced
IFN-panel self-attention at 24 h and increased NPC-marker-to-IFN attention at one
week, whereas these focal scGenePT changes remain close to zero.
Evidence: all four familiar mouse values plus equal-mouse means for four focal
query/key gene-panel pairs at layer 11, and separate RNA-effect agreement.
Backend: Python/matplotlib. Final format: 183 x 132 mm, 600-dpi PNG.
Same attention scale across time.
Descriptive statistics only. Gene-panel names are not input-cell state labels.
"""
from pathlib import Path
import argparse
import hashlib
import json
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from plot_attention_findings import COLORS, MODELS, MARKERS, NAMES, draw_rna

PAIRS = [
    ('Cell cycle', 'Cell cycle', 'Cycle query\n→ cycle key'),
    ('Cell cycle', 'Interferon and PD-L1', 'Cycle query\n→ IFN/PD-L1 key'),
    ('NPC markers', 'Interferon and PD-L1', 'NPC-marker query\n→ IFN/PD-L1 key'),
    ('Interferon and PD-L1', 'Interferon and PD-L1', 'IFN/PD-L1 query\n→ IFN/PD-L1 key'),
]

def draw_attention(ax, root, contrast, letter, title, source, show_labels):
    ax.text(-0.04, 1.10, letter, transform=ax.transAxes, ha='right',
            va='baseline', fontsize=9, weight='bold')
    ax.set_title(title, fontsize=8.5, loc='left', pad=12)
    for mi, model in enumerate(MODELS):
        data = pd.read_csv(root / model / 'mouse_modules.csv', dtype={'head': str})
        data = data[data.layer.eq(11) & data.contrast.eq(contrast)
                    & data.cell_type.eq('all') & data['head'].eq('mean')]
        for pi, (query, key, label) in enumerate(PAIRS):
            values = data[data.query_module.eq(query) & data.key_module.eq(key)].sort_values('Sample')
            assert len(values) == values.Sample.nunique() == 4
            y = pi + (-0.18 if mi == 0 else 0.18)
            delta = values.delta.to_numpy() * 1e4
            ax.scatter(delta, y + np.linspace(-0.15, 0.15, 4), s=12,
                       color=COLORS[model], marker=MARKERS[model], alpha=0.56, lw=0)
            ax.scatter(delta.mean(), y, s=44, marker=MARKERS[model],
                       facecolor='none', edgecolor=COLORS[model], linewidth=1.1)
            for _, row in values.iterrows():
                source.append({'panel': letter, 'model': model, 'contrast': contrast,
                               'Sample': row.Sample, 'layer': 11,
                               'query_module': query, 'key_module': key,
                               'delta': row.delta, 'plotted_delta_times_1e4': row.delta * 1e4})
    ax.axvline(0, color='#82878D', lw=0.8, zorder=0)
    ax.set_yticks(range(4), [p[2] if show_labels else '' for p in PAIRS])
    ax.tick_params(axis='y', length=0, pad=6)
    ax.set_ylim(3.55, -0.5)
    ax.set_xlim(-4.2, 4.2)
    ax.set_xticks([-4, -2, 0, 2, 4])
    ax.set_xlabel(r'Attention change ($\times 10^{-4}$)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_dir', type=Path)
    parser.add_argument('rna_metrics', type=Path)
    parser.add_argument('output_dir', type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.input_dir / 'manifest.json').read_text())
    assert manifest['status'] == 'completed'
    assert manifest['checkpoints']['scgpt_mmd']['epoch'] == 14
    assert manifest['checkpoints']['scgenept_mmd']['epoch'] == 57
    assert all(v['mmd_weight'] == 0.1 for v in manifest['checkpoints'].values())
    mpl.rcParams.update({'font.family': 'sans-serif',
                         'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                         'font.size': 7, 'svg.fonttype': 'none', 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.linewidth': 0.7, 'xtick.major.width': 0.6,
                         'ytick.major.width': 0.6, 'legend.frameon': False})
    fig = plt.figure(figsize=(7.205, 5.197))  # 183 x 132 mm
    grid = fig.add_gridspec(2, 2, height_ratios=[1.6, 1], left=0.29,
                           right=0.975, bottom=0.15, top=0.84, hspace=0.92, wspace=0.20)
    source = []
    draw_attention(fig.add_subplot(grid[0, 0]), args.input_dir, '24h_vs_ctrl',
                   'a', '24 hours versus control', source, True)
    draw_attention(fig.add_subplot(grid[0, 1]), args.input_dir, '1week_vs_ctrl',
                   'b', 'One week versus control', source, False)
    draw_rna(fig.add_subplot(grid[1, :]), pd.read_csv(args.rna_metrics), source)
    handles = [Line2D([], [], marker=MARKERS[m], color=COLORS[m], lw=0,
                      ms=5, label=NAMES[m]) for m in MODELS]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.61, 0.975),
               ncol=2, handletextpad=0.3, columnspacing=2, fontsize=8)
    fig.text(0.29, 0.075, 'Small points: four familiar mice. Open markers: equal-mouse means.',
             fontsize=6.7, color='#555B61')
    fig.text(0.29, 0.035, 'Layer 11, query attends to key. Same 128 source nuclei; no causal inference.',
             fontsize=6.7, color='#555B61')
    fig.savefig(args.output_dir / 'attention_timepoint_comparison.png', dpi=600)
    pd.DataFrame(source).to_csv(args.output_dir / 'attention_timepoint_source_data.csv', index=False)
    raw_paths = [args.input_dir / 'manifest.json', args.rna_metrics]
    raw_paths += [args.input_dir / m / 'mouse_modules.csv' for m in MODELS]
    qa = {'backend': 'Python/matplotlib', 'dimensions_mm': [183, 132],
          'source_paths_and_sha256': {str(p.relative_to(args.input_dir)) if p.is_relative_to(args.input_dir) else p.name:
          hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in raw_paths},
          'biological_replicates': 4, 'matched_source_nuclei': 128,
          'sampling': 'All four mouse values for four specified focal gene-panel pairs, separate 24 h and one-week comparisons. No mouse exclusions.',
          'statistics': 'Descriptive means and Pearson correlations across 2471 symbols; no inferential p values or confidence intervals.',
          'caveats': ['These are familiar source mice, not held-out-mouse generalisation results.',
                      'Gene-panel labels denote query/key gene groups, not input-cell states.',
                      'The all-zero scGenePT control flag was outside directly supervised configurations. Both time-point comparisons to this flag are diagnostic matched-label probes.',
                      'RNA correlations describe matched-label effects versus measured RNA contrasts and are separate from attention and held-out model evaluation.',
                      'Attention changes do not demonstrate causal regulation or radioresistance.'],
          'raster_policy': 'Single 600-dpi PNG.',
          'review_status': 'Pending rendered inspection'}
    (args.output_dir / 'attention_timepoint_qa.json').write_text(json.dumps(qa, indent=2) + '\n')
    plt.close(fig)

if __name__ == '__main__':
    main()
