"""Static scGenePT MMD-selected epoch57 graphs on the original common symbol axis.

Reuses the earlier k30, resolution1.5, five-seed graph and ORA functions.
Old selected/adaptive programme labels are not reused for new fixed partitions.
"""
import argparse
from pathlib import Path
import json
import hashlib
import time
import os

os.environ.setdefault("NUMBA_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from scipy import sparse
from sklearn.metrics import adjusted_rand_score, silhouette_score

import analyse_embeddings as prior

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b""):digest.update(chunk)
    return digest.hexdigest()

def comparison(first,second,c1,c2,l1,l2):
    sim1=first@first.T;sim2=second@second.T
    np.fill_diagonal(sim1,-np.inf);np.fill_diagonal(sim2,-np.inf)
    knn1=np.argsort(-sim1,axis=1,kind="stable")[:,:30]
    knn2=np.argsort(-sim2,axis=1,kind="stable")[:,:30]
    jaccard=np.array([len(set(a)&set(b))/len(set(a)|set(b)) for a,b in zip(knn1,knn2)])
    edges1=set(zip(*sparse.triu(c1,k=1).nonzero()))
    edges2=set(zip(*sparse.triu(c2,k=1).nonzero()))
    tri=np.triu_indices(len(first),1)
    return dict(median_top30_jaccard=np.median(jaccard),mean_top30_jaccard=jaccard.mean(),
                edge_jaccard=len(edges1&edges2)/len(edges1|edges2),
                fixed_partition_ARI=adjusted_rand_score(l1,l2),
                cosine_geometry_Pearson=np.corrcoef(sim1[tri],sim2[tri])[0,1])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True,
                        help="Output of analyse_embeddings.py extract and compare")
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="The scGenePT MMD-selected best_mmd_model.pt (epoch 57)")
    parser.add_argument("--gmt-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    previous, out, checkpoint = args.previous, args.out, args.checkpoint
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    started=time.time()
    genes=json.loads((previous/"common_genes.json").read_text())
    (out/"common_genes.json").write_text(json.dumps(genes)+"\n")
    features=pd.read_csv(previous/"scGenePT_MMD/eligible_features.csv")
    assert features.human_symbol.tolist()==genes
    ids=torch.tensor(features.vocab_id.to_numpy(),dtype=torch.long)
    state=torch.load(str(checkpoint),map_location="cpu",weights_only=True,mmap=True)
    if "model_state_dict" in state:state=state["model_state_dict"]
    token=prior.norm(state["encoder.embedding.weight"][ids].float(),state,"encoder.enc_norm")
    go=F.linear(state["gopt_encoder_f.embedding.weight"][ids].float(),
                state["gopt_encoder_f.fc.weight"].float(),state["gopt_encoder_f.fc.bias"].float())
    go=prior.norm(go,state,"gopt_encoder_f.enc_norm")
    branches={"token":prior.l2(token),"GO_all_projected":prior.l2(go),
              "fused_static_proxy":prior.l2(prior.norm(token+go,state,"ln"))}
    rows=[];comparisons=[];theme_rows=[]
    for branch,x in branches.items():
        branch_started=time.time();directory=out/("fixed_"+branch);directory.mkdir(exist_ok=True)
        np.save(out/(branch+".npy"),x)
        assert np.isfinite(x).all() and np.allclose(np.linalg.norm(x,axis=1),1)
        if (directory/"partitions.npz").exists():
            stored=np.load(directory/"partitions.npz");parts=stored["labels"];idx=int(stored["medoid_index"]);ari=stored["seed_ari"]
            c=sparse.load_npz(directory/"connectivities.npz")
        else:
            c,parts,idx,ari=prior.graph_fixed(x)
            sparse.save_npz(directory/"connectivities.npz",c)
            np.savez_compressed(directory/"partitions.npz",labels=parts,medoid_index=idx,seed_ari=ari)
        nodes=pd.DataFrame({"human_symbol":genes,"program_id":["P"+str(n+1).zfill(2) for n in parts[idx]]})
        nodes.to_csv(directory/"nodes.csv",index=False)
        ora=prior.ora(nodes,directory,root=out,gmt_dir=args.gmt_dir)
        size=nodes.groupby("program_id").size()
        sample=np.sort(np.random.default_rng(42).choice(len(x),1000,False))
        dist=1-np.clip(x[sample]@x[sample].T,-1,1);np.fill_diagonal(dist,0)
        rows.append(dict(branch=branch,checkpoint_epoch=57,n_genes=len(x),k=30,resolution=1.5,
                         n_programs=len(size),median_program_size=np.median(size),max_program_size=size.max(),
                         min_program_size=size.min(),medoid_seed=prior.SEEDS[idx],
                         median_seed_ari=np.median(ari[np.triu_indices(5,1)]),
                         silhouette=silhouette_score(dist,parts[idx][sample],metric="precomputed"),
                         global_ora_hits=int(ora.global_fdr.lt(.05).sum())))
        for run in ["scGenePT_MMD","scGenePT_noMMD"]:
            old=np.load(previous/run/(branch+".npy"))
            old_dir=previous/run/("fixed_"+branch)
            old_c=sparse.load_npz(old_dir/"connectivities.npz")
            old_z=np.load(old_dir/"partitions.npz")
            old_label=old_z["labels"][int(old_z["medoid_index"])]
            result=comparison(old,x,old_c,c,old_label,parts[idx])
            result.update(branch=branch,first=run,second="scGenePT_MMD_epoch57")
            comparisons.append(result)
        themes=ora[ora.term.isin(["HALLMARK::HALLMARK_INTERFERON_ALPHA_RESPONSE",
                                  "HALLMARK::HALLMARK_INTERFERON_GAMMA_RESPONSE",
                                  "HALLMARK::HALLMARK_E2F_TARGETS",
                                  "HALLMARK::HALLMARK_G2M_CHECKPOINT",
                                  "HALLMARK::HALLMARK_TNFA_SIGNALING_VIA_NFKB"])]
        theme_rows.append(themes.assign(branch=branch,checkpoint_epoch=57))
        print(branch,rows[-1],"seconds",round(time.time()-branch_started,1),flush=True)
    pd.DataFrame(rows).to_csv(out/"fixed_setting_summary.csv",index=False)
    pd.DataFrame(comparisons).to_csv(out/"representation_comparisons.csv",index=False)
    pd.concat(theme_rows).to_csv(out/"IFN_cellcycle_ORA.csv",index=False)
    provenance=dict(checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),
                    checkpoint_epoch=57,selection_metric="mmd",mmd_weight=.1,
                    axis_source=str(previous/"common_genes.json"),axis_sha256=sha(previous/"common_genes.json"),
                    analysis_reused=str(Path(prior.__file__).name),
                    analysis_reused_sha256=sha(prior.__file__),
                    script_sha256=sha(__file__),n_genes=len(genes),seconds=time.time()-started,
                    boundaries="Static token+GO proxy excludes values/flags. Fixed k30/resolution1.5 only; no adaptive search.")
    (out/"provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")
    print("Completed",round(time.time()-started,1),flush=True)
if __name__=="__main__":main()
