#!/usr/bin/env python3
"""Four-run static gene-association analysis; no model inference or retraining.

Commands: extract; full RUN; compare. Checkpoints are loaded weights_only=True.
Full uses the earlier 400-partition Louvain tuning procedure. Fixed-setting sensitivity uses k30,
resolution1.5, five seeds for all available static representation branches.
"""
import argparse
import ast
import hashlib
from itertools import combinations
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
import anndata as ad
import scanpy as sc
import networkx as nx
from scipy import sparse
from scipy.stats import hypergeom
from sklearn.metrics import adjusted_rand_score,silhouette_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from adaptive_louvain import LouvainAnalysisConfig, build_embedding_programs_louvain

HERE = Path(__file__).resolve().parent
RUNS={'scGPT_noMMD':'v13_regularise_34036','scGPT_MMD':'v13_regularise_34037',
      'scGenePT_noMMD':'scGenePT_MMD_adamson_Nov02-001521_33999',
      'scGenePT_MMD':'scGenePT_MMD_adamson_Nov02-051548_34000'}
PRIMARY={r:('fused_static_proxy' if r.startswith('scGenePT') else 'token') for r in RUNS}
SEEDS=(7,19,42,73,101)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'svg.fonttype':'none','savefig.dpi':300})

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def jwrite(p,x):Path(p).write_text(json.dumps(x,indent=2,default=str)+'\n')
def l2(x):return F.normalize(x,p=2,dim=1).detach().cpu().numpy().astype(np.float32)
def norm(x,s,p):return F.layer_norm(x,(x.shape[1],),s[p+'.weight'].float(),s[p+'.bias'].float(),eps=1e-5)
def bh(p):
    p=np.asarray(p,float);o=np.argsort(p);q=np.empty(len(p));q[o]=np.minimum.accumulate((p[o]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1];return np.minimum(q,1)
def savefig(fig,stem):
    fig.savefig(OUT/(stem+'.png'),bbox_inches='tight',dpi=300)
    plt.close(fig)
def libs(out, gmt_dir):
    universe=set(json.loads((out/'common_genes.json').read_text()));sets={};rows=[]
    for db,fn in [('HALLMARK','h.all.v2026.1.Hs.symbols.gmt'),('REACTOME','c2.cp.reactome.v2026.1.Hs.symbols.gmt')]:
        p=gmt_dir/fn
        for line in p.read_text().splitlines():
            a=line.split('\t');genes=set(a[2:])&universe
            if 10<=len(genes)<=500:sets[db+'::'+a[0]]=genes
        rows.append({'database':db,'file':str(p),'sha256':sha(p)})
    jwrite(out/'library_manifest.json',rows);return sets

def extract():
    OUT.mkdir(exist_ok=True,parents=True)
    vocab=json.loads((SOURCE/RUNS['scGPT_MMD']/'vocab.json').read_text());pad=vocab['<pad>']
    maps={};audits=[];axes={}
    for run,dirname in RUNS.items():
        p=SOURCE/dirname;names=np.array(json.loads((p/'gene_names.json').read_text()));ids=np.load(p/'gene_ids.npy');mask=np.load(p/'biological_gene_mask.npy')
        f=pd.DataFrame({'feature_index':np.arange(len(names)),'human_symbol':names,'vocab_id':ids,'biological':mask})
        f['eligible']=f.biological & f.vocab_id.ne(pad) & f.human_symbol.map(lambda x:x in vocab)
        assert all(vocab[g]==int(i) for g,i in zip(f.loc[f.eligible,'human_symbol'],f.loc[f.eligible,'vocab_id']))
        f['exclusion_reason']=np.where(~f.biological,'condition token',np.where(f.vocab_id.eq(pad),'unmapped biological symbol shares pad',''))
        f.to_csv(OUT/(run+'_feature_map.csv'),index=False);maps[run]=f;axes[run]=set(f.loc[f.eligible,'human_symbol'])
        audits.append(dict(run=run,n_features=len(f),n_biological=int(mask.sum()),n_unique_biological_symbols=int(f[f.biological].human_symbol.nunique()),n_pad_biological=int((f.biological&f.vocab_id.eq(pad)).sum()),n_eligible_symbols=len(axes[run])))
    common=set.intersection(*axes.values())
    order=list(dict.fromkeys(maps['scGPT_MMD'].loc[maps['scGPT_MMD'].human_symbol.isin(common),'human_symbol']))
    assert len(order)==2471
    jwrite(OUT/'common_genes.json',order);pd.DataFrame(audits).to_csv(OUT/'feature_support_audit.csv',index=False)
    metadata=[]
    for run,dirname in RUNS.items():
        start=time.time();p=SOURCE/dirname;d=OUT/run;d.mkdir(exist_ok=True)
        s=torch.load(p/'best_model.pt',map_location='cpu',weights_only=True)
        if 'model_state_dict' in s:s=s['model_state_dict']
        f=maps[run];group=f[f.eligible].groupby('human_symbol').feature_index.apply(lambda x:tuple(x.astype(int))).to_dict()
        features=pd.DataFrame({'feature_index':[group[g][0] for g in order],'model_gene':order,'human_symbol':order,'vocab_id':[vocab[g] for g in order],'source_feature_indices':[group[g] for g in order]})
        features['source_feature_count']=features.source_feature_indices.map(len);features.to_csv(d/'eligible_features.csv',index=False)
        ids=torch.tensor(features.vocab_id.to_numpy(),dtype=torch.long)
        token=norm(s['encoder.embedding.weight'][ids].float(),s,'encoder.enc_norm');branches={'token':l2(token)}
        branch_semantics={'token':'checkpoint scGPT gene-token lookup -> learned LayerNorm -> L2; no expression or perturbation inputs'}
        if run.startswith('scGenePT'):
            go=F.linear(s['gopt_encoder_f.embedding.weight'][ids].float(),s['gopt_encoder_f.fc.weight'].float(),s['gopt_encoder_f.fc.bias'].float())
            go=norm(go,s,'gopt_encoder_f.enc_norm')
            branches['GO_all_projected']=l2(go)
            branches['fused_static_proxy']=l2(norm(token+go,s,'ln'))
            branch_semantics.update(GO_all_projected='GO-all GPT text lookup -> learned 1536-to-512 linear projection -> LayerNorm -> L2; attribute gopt_encoder_f also handles GO-all',
                fused_static_proxy='LayerNorm(scGPT token branch + GO-all projected branch) -> L2; expression-free/perturbation-free static proxy, not contextual model encoding')
        for name,x in branches.items():
            np.save(d/(name+'.npy'),x)
            metadata.append(dict(run=run,branch=name,primary=name==PRIMARY[run],n_genes=len(x),n_dimensions=x.shape[1],semantics=branch_semantics[name],checkpoint=str(p/'best_model.pt'),checkpoint_sha256=sha(p/'best_model.pt')))
        jwrite(d/'checkpoint_tensor_shapes.json',{k:list(v.shape) for k,v in s.items() if hasattr(v,'shape')})
        print('extracted',run,list(branches),'seconds',round(time.time()-start,2),flush=True)
    pd.DataFrame(metadata).to_csv(OUT/'representation_manifest.csv',index=False)
    jwrite(OUT/'provenance.json',dict(script_sha256=sha(__file__),legacy_source=str(HERE/'adaptive_louvain.py'),legacy_sha256=sha(HERE/'adaptive_louvain.py'),
        official_reference={str(p.name):sha(p) for p in (OUT/'source_reference').glob('*.py')},
        source_urls=['https://raw.githubusercontent.com/czi-ai/scGenePT/main/models/scGenePT.py','https://raw.githubusercontent.com/czi-ai/scGenePT/main/utils/data_loading.py'],
        source_limitation='Current official main snapshot verifies branch semantics; HPC repository commit not exported.',
        scope='Static, undirected weighted gene-association graphs; no regulatory direction or treatment-specific rewiring inferred.',
        software=dict(torch=torch.__version__,numpy=np.__version__,scanpy=sc.__version__,networkx=nx.__version__)))

def ora(nodes,out,*,root,gmt_dir):
    sets=libs(root,gmt_dir);rows=[];M=len(nodes)
    for pid,f in nodes.groupby('program_id'):
        genes=set(f.human_symbol);N=len(genes)
        for term,gs in sets.items():
            overlap=genes&gs
            rows.append(dict(program_id=pid,term=term,n_program_genes=N,n_pathway_genes=len(gs),overlap=len(overlap),overlap_genes=';'.join(sorted(overlap)),p=hypergeom.sf(len(overlap)-1,M,len(gs),N)))
    df=pd.DataFrame(rows);df['global_fdr']=bh(df.p);df['within_program_fdr']=df.groupby('program_id').p.transform(bh)
    df.sort_values(['global_fdr','p']).to_csv(out/'program_ora.csv',index=False)
    return df

def full(run):
    d=OUT/run;target=d/'selected';target.mkdir(exist_ok=True)
    if (target/'complete.json').exists():print('already complete',run);return
    config=LouvainAnalysisConfig()
    feat=pd.read_csv(d/'eligible_features.csv');feat.source_feature_indices=feat.source_feature_indices.map(ast.literal_eval)
    x=np.load(d/(PRIMARY[run]+'.npy'));result={'embeddings':x,'eligible_features':feat}
    original=nx.algorithms.community.louvain_communities;parts=[];meta=[];start=time.time()
    def recorder(graph,*args,**kwargs):
        c=len(parts);comm=original(graph,*args,**kwargs);comm=sorted(comm,key=lambda z:(-len(z),min(z)));label=np.full(len(graph),-1,dtype=np.int32)
        for j,g in enumerate(comm):label[list(g)]=j
        parts.append(label);meta.append(dict(call=c,k=config.neighbor_grid[c//80],resolution=kwargs['resolution'],seed=kwargs['seed']))
        if len(parts)%40==0:print(run,len(parts),'/400 elapsed',round(time.time()-start,1),flush=True)
        return comm
    nx.algorithms.community.louvain_communities=recorder
    try:mods=build_embedding_programs_louvain(config,result)
    finally:nx.algorithms.community.louvain_communities=original
    for key in ['nodes','edges','module_sizes','tuning','selection','stability','program_stability']:mods[key].to_csv(target/(key+'.csv'),index=False)
    np.savez_compressed(target/'all_partitions.npz',labels=np.stack(parts));pd.DataFrame(meta).to_csv(target/'partition_index.csv',index=False)
    sparse.save_npz(target/'connectivities.npz',mods['connectivities']);df=ora(mods['nodes'],target,root=OUT,gmt_dir=GMT)
    g=nx.from_scipy_sparse_array(mods['connectivities']);g.remove_edges_from(nx.selfloop_edges(g))
    summary=dict(run=run,branch=PRIMARY[run],n_genes=len(x),n_edges=g.number_of_edges(),n_components=nx.number_connected_components(g),
        n_programs=len(mods['module_sizes']),n_ora_global_fdr05=int(df.global_fdr.lt(.05).sum()),n_ora_within_program_fdr05_overlap3=int((df.within_program_fdr.lt(.05)&df.overlap.ge(3)).sum()),
        n_programs_with_global_hit=int(df.loc[df.global_fdr.lt(.05),'program_id'].nunique()),selection=mods['selection'].iloc[0].to_dict(),seconds=time.time()-start)
    jwrite(target/'complete.json',summary);print(json.dumps(summary),flush=True)

def graph_fixed(x):
    a=ad.AnnData(x.copy());sc.pp.neighbors(a,n_neighbors=30,use_rep='X',metric='cosine',random_state=42)
    c=a.obsp['connectivities'].tocsr().astype(np.float32);g=nx.from_scipy_sparse_array(c);g.remove_edges_from(nx.selfloop_edges(g));parts=[]
    for seed in SEEDS:
        comm=nx.community.louvain_communities(g,weight='weight',resolution=1.5,seed=seed);comm=sorted(comm,key=lambda z:(-len(z),min(z)));lab=np.zeros(len(x),int)
        for i,s in enumerate(comm):lab[list(s)]=i
        parts.append(lab)
    ari=np.array([[adjusted_rand_score(x,y) for y in parts] for x in parts]);i=int(np.argmax((ari.sum(1)-1)/4))
    return c,np.stack(parts),i,ari

def compare():
    reps=pd.read_csv(OUT/'representation_manifest.csv');genes=json.loads((OUT/'common_genes.json').read_text());summary=[];objects={}
    for r in reps.itertuples():
        key=r.run+'/'+r.branch;x=np.load(OUT/r.run/(r.branch+'.npy'));d=OUT/r.run/('fixed_'+r.branch);d.mkdir(exist_ok=True)
        if not (d/'partitions.npz').exists():
            c,parts,idx,ari=graph_fixed(x);sparse.save_npz(d/'connectivities.npz',c);np.savez_compressed(d/'partitions.npz',labels=parts,medoid_index=idx,seed_ari=ari)
        else:
            c=sparse.load_npz(d/'connectivities.npz');z=np.load(d/'partitions.npz');parts=z['labels'];idx=int(z['medoid_index']);ari=z['seed_ari']
        sim=np.clip(x@x.T,-1,1);np.fill_diagonal(sim,-np.inf);knn=np.argsort(-sim,axis=1,kind='stable')[:,:30];np.save(d/'top30_neighbours.npy',knn)
        n=pd.DataFrame({'human_symbol':genes,'program_id':['P'+str(a+1).zfill(2) for a in parts[idx]]});n.to_csv(d/'nodes.csv',index=False)
        oradf=ora(n,d,root=OUT,gmt_dir=GMT);size=n.groupby('program_id').size();rng=np.random.default_rng(42);sample=np.sort(rng.choice(len(x),1000,False));dist=1-np.clip(x[sample]@x[sample].T,-1,1);np.fill_diagonal(dist,0)
        row=dict(run=r.run,branch=r.branch,k=30,resolution=1.5,medoid_seed=SEEDS[idx],n_programs=len(size),median_program_size=float(size.median()),min_program_size=int(size.min()),max_program_size=int(size.max()),median_seed_ari=float(np.median(ari[np.triu_indices(5,1)])),silhouette=float(silhouette_score(dist,parts[idx][sample],metric='precomputed')),global_ora_hits=int(oradf.global_fdr.lt(.05).sum()),n_annotated_programs=int(oradf.loc[oradf.global_fdr.lt(.05),'program_id'].nunique()))
        summary.append(row);objects[key]=(x,c,parts[idx],knn);print('fixed complete',key,row,flush=True)
    pd.DataFrame(summary).to_csv(OUT/'fixed_setting_summary.csv',index=False)
    comparison=[];gene_rows=[]
    pairs=[]
    for family in ['scGPT','scGenePT']:
        branches=['token'] if family=='scGPT' else ['token','GO_all_projected','fused_static_proxy']
        pairs.extend([(family+'_noMMD/'+b,family+'_MMD/'+b,'within_family_MMD_comparison') for b in branches])
    for run in ['scGenePT_noMMD','scGenePT_MMD']:
        pairs.extend([(run+'/'+a,run+'/'+b,'within_checkpoint_branch_comparison') for a,b in combinations(['token','GO_all_projected','fused_static_proxy'],2)])
    for a,b,scope in pairs:
        xa,ca,la,ka=objects[a];xb,cb,lb,kb=objects[b]
        js=np.array([len(set(i)&set(j))/len(set(i)|set(j)) for i,j in zip(ka,kb)])
        ea=set(zip(*sparse.triu(ca,k=1).nonzero()));eb=set(zip(*sparse.triu(cb,k=1).nonzero()))
        tri=np.triu_indices(len(xa),1);sima=(xa@xa.T)[tri];simb=(xb@xb.T)[tri]
        comparison.append(dict(first=a,second=b,scope=scope,n_genes=len(genes),median_top30_jaccard=float(np.median(js)),mean_top30_jaccard=float(js.mean()),edge_jaccard=len(ea&eb)/len(ea|eb),fixed_partition_ARI=adjusted_rand_score(la,lb),cosine_geometry_Pearson=float(np.corrcoef(sima,simb)[0,1]),median_same_gene_cosine=float(np.median(np.einsum('ij,ij->i',xa,xb)))))
        gene_rows.extend(dict(first=a,second=b,gene=g,top30_jaccard=float(j)) for g,j in zip(genes,js))
    comparisons=pd.DataFrame(comparison);comparisons.to_csv(OUT/'representation_comparisons.csv',index=False);pd.DataFrame(gene_rows).to_csv(OUT/'per_gene_neighbour_robustness.csv',index=False)
    primary=[]
    for run in RUNS:
        p=OUT/run/'selected/complete.json'
        if p.exists():
            r=json.loads(p.read_text());r.update(r.pop('selection'));primary.append(r)
    pd.DataFrame(primary).to_csv(OUT/'selected_network_summary.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(13,4));sub=comparisons[comparisons.scope.eq('within_family_MMD_comparison')];names=[s.split('/')[0].replace('_noMMD','')+' '+s.split('/')[1] for s in sub['first']]
    for ax,col,title in zip(axes,['median_top30_jaccard','edge_jaccard','fixed_partition_ARI'],['Gene-neighbour preservation','Graph-edge preservation','Programme membership agreement']):
        ax.barh(names,sub[col],color=['#0072B2','#009E73','#E69F00','#CC79A7']);ax.set_xlim(0,1);ax.set_xlabel(col.replace('_',' '));ax.set_title(title);ax.invert_yaxis()
    fig.suptitle('Within-family no-MMD vs MMD: fixed common genes, k=30, resolution=1.5');fig.tight_layout();savefig(fig,'within_family_network_preservation')
    print(comparisons.to_string(index=False),flush=True)

def main():
    global OUT, SOURCE, GMT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["extract", "full", "compare"])
    parser.add_argument("run", nargs="?", choices=tuple(RUNS),
                        help="Run key for the adaptive Louvain search")
    parser.add_argument("--runs-root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gmt-dir", type=Path)
    args = parser.parse_args()
    OUT, SOURCE, GMT = args.out, args.runs_root, args.gmt_dir
    torch.set_num_threads(4)
    if args.mode == "extract":
        if SOURCE is None:
            parser.error("--runs-root is required for extract")
        extract()
    else:
        if GMT is None:
            parser.error("--gmt-dir is required for full and compare")
        if args.mode == "full":
            if args.run is None:
                parser.error("full requires a run key")
            full(args.run)
        else:
            compare()


if __name__ == "__main__":
    main()
