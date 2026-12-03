"""Descriptive current-checkpoint expression overlays on fixed static programmes."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

CONTRASTS=[('ctrl','IR-24h'),('ctrl','IR-1week'),('IR-24h','IR-1week')]

def mean_by_mouse(x,meta):
    means={}
    for (condition,sample),g in meta.groupby(['condition','Sample'],sort=False):
        means[(condition,sample)]=x[g.index.to_numpy()].mean(0,dtype=np.float64)
    out={condition:np.stack([v for (c,s),v in means.items() if c==condition]).mean(0)
         for condition in meta.condition.unique()}
    counts={c:sum(cc==c for cc,s in means) for c in out}
    return out,counts

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attention", type=Path, required=True,
                        help="Attention output for scGPT epoch 14 and scGenePT epoch 57")
    parser.add_argument("--scgpt-export", type=Path, required=True)
    parser.add_argument("--previous-embedding", type=Path, required=True,
                        help="Output of analyse_embeddings.py extract and compare")
    parser.add_argument("--epoch57-embedding", type=Path, required=True,
                        help="Output of analyse_epoch57.py")
    parser.add_argument("--theme-map", type=Path, required=True,
                        help="The embedding_pathway_source_data.csv table")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    genes = json.loads((args.epoch57_embedding/'common_genes.json').read_text())
    out, attn, run = args.out, args.attention, args.scgpt_export
    out.mkdir(parents=True, exist_ok=True)
    fmap=pd.read_csv(attn/'common_feature_map.csv')
    positions={gene:fmap.index[fmap.gene.eq(gene)].to_numpy() for gene in genes}
    assert all(len(v)>0 for v in positions.values())
    meta=pd.read_csv(run/'test_metadata.csv')
    raw=np.load(run/'test_expression.npy',mmap_mode='r')
    observed=np.stack([raw[:,fmap.loc[positions[g],'scgpt_mmd_export_column'].to_numpy()].mean(1) for g in genes],axis=1)
    obs,nobs=mean_by_mouse(observed,meta)
    selected=pd.read_csv(attn/'selected_control_nuclei.csv').set_index('cell_id')
    rows=[];gene_rows=[]
    display=pd.read_csv(args.theme_map)
    for model,epoch,nodesfile,orafile,column in [
        ('scgpt_mmd',14,args.previous_embedding/'scGPT_MMD/fixed_token/nodes.csv',args.previous_embedding/'scGPT_MMD/fixed_token/program_ora.csv','scGPT_token_e14'),
        ('scgenept_mmd',57,args.epoch57_embedding/'fixed_fused_static_proxy/nodes.csv',args.epoch57_embedding/'fixed_fused_static_proxy/program_ora.csv','scGenePT_fused_e57')]:
        z=np.load(attn/model/'matched_predictions.npz')
        assert np.array_equal(z['feature_positions'],fmap.feature_position)
        preds=z['predictions']
        assert list(z['conditions'])==['ctrl','IR-24h','IR-1week']
        smeta=selected.loc[z['cell_ids']].reset_index()
        assert smeta.Sample.value_counts().eq(32).all() and len(smeta)==128
        p={}
        for i,condition in enumerate(z['conditions']):
            unique=np.stack([preds[i,:,positions[g]].mean(0) for g in genes],axis=1)
            # Advanced indexing above is feature × cell, then mean across features.
            assert unique.shape==(128,2471)
            current=smeta.assign(condition=condition)
            p[condition]=mean_by_mouse(unique,current)[0][condition]
        nodes=pd.read_csv(nodesfile).set_index('human_symbol').loc[genes]
        ora=pd.read_csv(orafile).sort_values(['global_fdr','p'])
        best=ora.drop_duplicates('program_id').set_index('program_id')
        for baseline,target in CONTRASTS:
            od=obs[target]-obs[baseline];pdiff=p[target]-p[baseline]
            for i,g in enumerate(genes):
                gene_rows.append(dict(model=model,epoch=epoch,baseline=baseline,condition=target,gene=g,
                                      observed_delta=od[i],predicted_delta=pdiff[i]))
            for pid in nodes.program_id.unique():
                idx=np.where(nodes.program_id.to_numpy()==pid)[0];o=od[idx];v=pdiff[idx]
                themes=display[display.representation.eq(column)&display.program_id.eq(pid)].pathway_label.tolist()
                rows.append(dict(model=model,epoch=epoch,partition='fixed_token' if epoch==14 else 'fixed_fused_static_proxy',
                    program_id=pid,display_themes=';'.join(themes),top_ORA_term=best.loc[pid,'term'],top_ORA_global_fdr=best.loc[pid,'global_fdr'],
                    baseline=baseline,condition=target,n_genes=len(idx),
                    observed_mean_gene_delta=o.mean(),predicted_mean_gene_delta=v.mean(),
                    observed_mean_absolute_gene_delta=np.abs(o).mean(),predicted_mean_absolute_gene_delta=np.abs(v).mean(),
                    gene_direction_matches=int((np.sign(o)==np.sign(v)).sum()),gene_delta_pearson=pearsonr(o,v).statistic,
                    observed_baseline_mice=nobs[baseline],observed_target_mice=nobs[target],
                    predicted_source_mice=4,predicted_source_cells=128))
    pd.DataFrame(rows).to_csv(out/'timepoint_programme_overlays.csv',index=False)
    pd.DataFrame(gene_rows).to_csv(out/'timepoint_gene_overlays.csv',index=False)
    (out/'timepoint_overlay_scope.json').write_text(json.dumps({
        'conditions':'Each source control receives ctrl, IR-24h and IR-1week flags; matched predicted contrasts.',
        'observed':'Equal-mouse averages of independent observed control,24h,one-week groups from saved test expression.',
        'normalisation':'Saved model input expression; arithmetic gene means within static programmes, no SD scaling.',
        'background_genes':2471,'predicted_control_cells':128,'predicted_source_mice':4,
        'observed_mice_per_group':nobs,'tests':'None; descriptive overlays, not new enrichment or biological replicate inference.',
        'limits':'Cross-sectional populations, current cell split and source-control sensitivity probe; no within-cell trajectory or causal survival inference.'
    },indent=2)+'\n')
    d=pd.DataFrame(rows)
    print(d[d.display_themes.ne('')][['model','program_id','display_themes','baseline','condition','n_genes','observed_mean_gene_delta','predicted_mean_gene_delta','gene_direction_matches','gene_delta_pearson']].to_string(index=False))

if __name__=='__main__':main()
