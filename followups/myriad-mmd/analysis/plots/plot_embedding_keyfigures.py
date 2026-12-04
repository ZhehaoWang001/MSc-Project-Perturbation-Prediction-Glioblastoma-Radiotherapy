"""Reproducible static embedding pathway and neighbourhood key figures."""
from pathlib import Path
import json
import hashlib
import argparse
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 7, 'axes.titlesize': 8, 'axes.labelsize': 7,
    'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.spines.right': False, 'axes.spines.top': False,
    'axes.linewidth': .6, 'legend.frameon': False,
    'pdf.fonttype': 42, 'svg.fonttype': 'none',
    'savefig.dpi': 400,
})

def representation_sources(previous, epoch57):
    return [
        ('scGPT_token_e14', 'scGPT\nToken · e14', previous/'scGPT_MMD/fixed_token/program_ora.csv'),
        ('scGenePT_token_e57', 'scGenePT\nToken · e57', epoch57/'fixed_token/program_ora.csv'),
        ('scGenePT_GO_e57', 'scGenePT\nGO projection · e57', epoch57/'fixed_GO_all_projected/program_ora.csv'),
        ('scGenePT_fused_e57', 'scGenePT\nStatic fusion · e57', epoch57/'fixed_fused_static_proxy/program_ora.csv'),
    ]


PATHWAYS = [
    ('IFNα response', 'HALLMARK::HALLMARK_INTERFERON_ALPHA_RESPONSE'),
    ('IFNγ response', 'HALLMARK::HALLMARK_INTERFERON_GAMMA_RESPONSE'),
    ('E2F targets', 'HALLMARK::HALLMARK_E2F_TARGETS'),
    ('G2M checkpoint', 'HALLMARK::HALLMARK_G2M_CHECKPOINT'),
    ('DNA repair', 'REACTOME::REACTOME_DNA_REPAIR'),
    ('TNFα / NFκB signalling', 'HALLMARK::HALLMARK_TNFA_SIGNALING_VIA_NFKB'),
    ('EMT-associated genes', 'HALLMARK::HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION'),
    ('Neuronal system', 'REACTOME::REACTOME_NEURONAL_SYSTEM'),
]

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(fig, stem, out):
    fig.savefig(out/f'{stem}.png', dpi=400, bbox_inches='tight', facecolor='white')
    plt.close(fig)

def data(sources, out):
    rows=[]
    for column, label, file in sources:
        d=pd.read_csv(file)
        assert d.term.nunique() == 366
        for row_label, term in PATHWAYS:
            candidates=d[d.term.eq(term)].sort_values(
                ['global_fdr','overlap','program_id'], ascending=[True,False,True])
            assert len(candidates)>0
            row=candidates.iloc[0].to_dict()
            row.update(representation=column, column_label=label.replace('\n',' '),
                       pathway_label=row_label, graph_background_genes=2471,
                       tested_pathways=366, tests_in_BH_family=len(d),
                       overlap_fraction=row['overlap']/row['n_pathway_genes'],
                       significant=row['global_fdr']<.05, source_path=f'{file.parent.name}/{file.name}')
            rows.append(row)
    d=pd.DataFrame(rows)
    assert len(d)==32 and np.isfinite(d.global_fdr).all()
    d.to_csv(out/'embedding_pathway_source_data.csv', index=False)
    return d

def pathways(d, sources, out):
    fig,ax=plt.subplots(figsize=(7.2047, 5.3937))  # 183 × 137 mm
    fig.subplots_adjust(left=.245, right=.965, bottom=.255, top=.80)
    fig.text(.028,.975,'Shared biological programmes in MMD-selected embeddings',
             fontsize=10, weight='bold', va='top')
    fig.text(.028,.932,'Static gene associations on the same 2,471-gene universe',
             fontsize=8, color='#4D555B', va='top')
    fig.text(.028,.87,'a', weight='bold', fontsize=9)
    cmap=mpl.colormaps['Blues']; norm=Normalize(0,40)
    for xi,(column,_,_) in enumerate(sources):
        for yi,(label,_) in enumerate(PATHWAYS):
            row=d[d.representation.eq(column)&d.pathway_label.eq(label)].iloc[0]
            x=xi*1.25
            area=210*row.overlap_fraction+12
            q=row.global_fdr
            # A strictly positive lower bound protects the logarithm from q=0.
            color=cmap(norm(min(-np.log10(max(q,1e-300)),40)))
            ax.scatter(x,yi,s=area,facecolors=color if q<.05 else 'white',
                       edgecolors='#43637A' if q<.05 else '#AEB5BB',linewidths=.65,zorder=3)
            ax.text(x+.14,yi,f'{int(row.overlap)}/{int(row.n_pathway_genes)}',
                    ha='left',va='center',fontsize=6.6,color='#262D33' if q<.05 else '#858D94')
    ax.set_xticks(np.arange(4)*1.25)
    ax.set_xticklabels([label for _,label,_ in sources],linespacing=1.5)
    ax.xaxis.tick_top();ax.tick_params(axis='x',length=0,pad=13)
    ax.set_yticks(range(8));ax.set_yticklabels([p[0] for p in PATHWAYS])
    ax.tick_params(axis='y',length=0,pad=10)
    ax.set_xlim(-.34,4.35);ax.set_ylim(7.5,-.5)
    ax.spines[['left','bottom','right','top']].set_visible(False)
    for yi in [1.5,4.5,6.5]:ax.axhline(yi,color='#DCE1E5',lw=.6,zorder=0)
    for xi in np.arange(4)*1.25:ax.axvline(xi,color='#EEF1F4',lw=.5,zorder=0)
    cax=fig.add_axes([.255,.165,.29,.020])
    cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=cax,orientation='horizontal')
    cb.set_ticks([0,10,20,30,40]);cb.set_ticklabels(['0','10','20','30','≥40'])
    cb.ax.tick_params(length=2,labelsize=6)
    cb.set_label('−log10(global FDR)',fontsize=7,labelpad=2)
    for x,frac in zip([.66,.745,.84],[.1,.4,.8]):
        fig.add_artist(plt.Line2D([x],[.174],marker='o',markersize=np.sqrt(210*frac+12),
                                 markerfacecolor='#8BA9BF',markeredgecolor='#43637A',
                                 markeredgewidth=.5,transform=fig.transFigure,linestyle=''))
        fig.text(x+.02,.174,f'{int(frac*100)}%',va='center',fontsize=6.5)
    fig.text(.65,.125,'Pathway coverage within programme',fontsize=6.5)
    fig.text(.028,.065,'Counts = overlap / available pathway genes. Grey open dots: FDR ≥ 0.05.',
             fontsize=6.6,color='#4D555B')
    fig.text(.028,.025,'Best-enriched programme per pathway; BH across all programme–pathway tests within each branch.\n'
             'GO is an input prior. Static fusion excludes expression and perturbation inputs; enrichment has no response direction.',
             fontsize=6.2,color='#4D555B',linespacing=1.45)
    save(fig,'embedding_biological_programmes',out)

def preservation(previous, epoch57, out):
    old=pd.read_csv(previous/'representation_comparisons.csv')
    new=pd.read_csv(epoch57/'representation_comparisons.csv')
    rows=[]
    r=old[old['first'].eq('scGPT_noMMD/token')&old['second'].eq('scGPT_MMD/token')].iloc[0]
    rows.append(dict(comparison='noMMD vs MMD-selected',branch='scGPT token',
                     median_top30_jaccard=r.median_top30_jaccard,family='scGPT'))
    for branch,label in [('token','scGenePT token'),('GO_all_projected','scGenePT GO projection'),('fused_static_proxy','scGenePT static fusion')]:
        r=new[new['first'].eq('scGenePT_noMMD')&new.branch.eq(branch)].iloc[0]
        rows.append(dict(comparison='noMMD vs MMD-selected',branch=label,
                         median_top30_jaccard=r.median_top30_jaccard,family='scGenePT'))
    for branch,label in [('token','Token'),('GO_all_projected','GO projection'),('fused_static_proxy','Static fusion')]:
        r=new[new['first'].eq('scGenePT_MMD')&new.branch.eq(branch)].iloc[0]
        rows.append(dict(comparison='scGenePT epoch28 vs epoch57',branch=label,
                         median_top30_jaccard=r.median_top30_jaccard,family='scGenePT'))
    d=pd.DataFrame(rows);d.to_csv(out/'embedding_preservation_source_data.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(7.2047,3.0709),gridspec_kw={'width_ratios':[1.15,1]})  # 183 × 78 mm
    fig.subplots_adjust(left=.225,right=.97,bottom=.30,top=.75,wspace=.75)
    fig.text(.025,.96,'Local gene neighbourhoods change most in the GO projection',
             fontsize=9.5,weight='bold',va='top')
    for i,(ax,group) in enumerate(zip(axes,d.comparison.unique())):
        sub=d[d.comparison.eq(group)]
        colors=['#4477AA' if f=='scGPT' else '#CC8844' for f in sub.family]
        y=np.arange(len(sub));ax.barh(y,sub.median_top30_jaccard,color=colors,height=.58)
        for j,value in enumerate(sub.median_top30_jaccard):ax.text(value+.025,j,f'{value:.3f}',va='center',fontsize=7)
        ax.set_yticks(y);ax.set_yticklabels(sub.branch);ax.invert_yaxis()
        ax.set_xlim(0,1.15);ax.set_xticks([0,.5,1]);ax.set_xticklabels(['0','0.5','1.0'])
        ax.set_xlabel('Median top-30 neighbour Jaccard')
        ax.set_title('noMMD vs MMD-selected' if i==0 else 'scGenePT: epoch 28 → 57',fontsize=8,pad=10)
        ax.spines[['left','top','right']].set_visible(False);ax.tick_params(axis='y',length=0)
        ax.text(-.08,1.12,chr(97+i),transform=ax.transAxes,fontweight='bold',fontsize=9)
    fig.text(.025,.10,'Median across the same 2,471 genes. A value of 1 means identical top-30 gene neighbours.',fontsize=6.5,color='#4D555B')
    fig.text(.025,.045,'Selected checkpoints from separate training runs are descriptive comparisons. Stable static vectors do not imply stable attention or response predictions.',fontsize=6.2,color='#4D555B')
    save(fig,'embedding_neighbourhood_preservation',out)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--epoch57", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    sources = representation_sources(args.previous, args.epoch57)
    d = data(sources, out)
    pathways(d, sources, out)
    preservation(args.previous, args.epoch57, out)
    (out/'figure_provenance.json').write_text(json.dumps({
        'sources':{representation:sha(p) for representation,_,p in sources},
        'plot_script_sha256':sha(__file__),
        'background_genes':2471,'pathways_per_branch':366,
        'selection':'Lowest global FDR, then highest overlap, then programme ID',
        'exports':['png'],'backend':'Python matplotlib',
    },indent=2)+'\n')
    print('Created embedding key figures and source data.')


if __name__ == '__main__':
    main()
