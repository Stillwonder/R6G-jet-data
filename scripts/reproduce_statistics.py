"""Replay current full-sample PCA and all condition bootstrap intervals.
Writes generated products separately; never changes input data or state labels.
"""
import argparse
from pathlib import Path
import numpy as np
from common import ROOT,read_csv,write_csv,project,save_json

def run(root,out):
    rows=read_csv(root/'data/per_frame.csv'); ref=read_csv(root/'data/per_condition.csv')
    pcs=project(rows,root)
    x=np.log1p([[float(r[k]) for k in ['a','ell_um','ns','nc']] for r in rows])
    z=(x-x.mean(0))/x.std(0,ddof=1);cov=np.cov(z.T);ev,v=np.linalg.eigh(cov);load=v[:,-1]*np.sign(v[:,-1].sum())
    replay=z@load
    assert np.max(abs(replay-pcs))<1e-10
    assert np.max(abs(pcs-np.array([float(r['PC1']) for r in rows])))<1e-10
    rng=np.random.default_rng(502026); result=[];errors=[]
    metric_columns=dict(S='state_score',PC1='PC1',Ba='Ba',Bl='Bl',We='We_g',Ba_minus2='Ba_axis_minus2px',Ba_plus2='Ba_axis_plus2px')
    for g in ref:
        r=[x for x in rows if x['condition_id']==g['condition_id']]
        d=dict(condition_order=g['condition_order'],condition_id=g['condition_id'],concentration_molL=g['concentration_molL'],energy_mJ=g['energy_mJ'],delay_us=15,
               n_frames=len(r),n_active=sum(x['Ba']!='' for x in r),mean_ell_over_R=float(np.mean([float(x['ell_um'])/96.5 for x in r])))
        for k,col in metric_columns.items():
            a=np.array([float(x[col]) for x in r if x[col]!=''])
            vals=(float(a.mean()),*map(float,np.quantile(a[rng.integers(len(a),size=(2000,len(a)))].mean(1),[.025,.975]))) if len(a) else ('','','')
            for suffix,value in zip(['','_lo','_hi'],vals):d[k+suffix]=value
        for st in range(6):d[f'S{st}_count']=sum(int(x['state_score'])==st for x in r)
        for k,value in d.items():
            if k in ['condition_id']:assert value==g[k]
            elif value=='' or g[k]=='':assert str(value)==str(g[k]),(g['condition_id'],k,value,g[k])
            else:errors.append(abs(float(value)-float(g[k])))
        result.append(d)
    assert max(errors)<1e-9,max(errors)
    out.mkdir(parents=True,exist_ok=True);write_csv(out/'per_condition.csv',result)
    write_csv(out/'pca_scores.csv',[dict(condition_id=r['condition_id'],frame_id=r['frame_id'],PC1=float(p)) for r,p in zip(rows,pcs)])
    report=dict(frames=len(rows),conditions=len(ref),explained_variance_ratio=float(ev[-1]/ev.sum()),loadings=load.tolist(),
        eigenpair_residual=float(np.linalg.norm(cov@load-ev[-1]*load)),max_frozen_PC1_difference=float(np.max(abs(replay-pcs))),
        max_condition_numeric_difference=max(errors),all_bootstrap_intervals_replayed=True,all_state_row_counts_match=True)
    save_json(out/'statistics_checks.json',report);print(report)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--output-dir',type=Path)
    a=p.parse_args();run(a.root.resolve(),a.output_dir or a.root/'results/recomputed')
