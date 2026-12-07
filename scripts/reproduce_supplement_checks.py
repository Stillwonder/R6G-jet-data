"""Recheck current identifier subsets and frozen independent-delay selection.
Primary frame numbers are identifiers, not verified acquisition timestamps.
"""
import argparse,re,json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from common import ROOT,read_csv,write_csv,save_json

def rho(x,y):
    return float(spearmanr(x,y).statistic) if len(set(x))>1 and len(set(y))>1 else None

def run(root,out):
    out.mkdir(parents=True,exist_ok=True);frames=read_csv(root/'data/per_frame.csv');groups=read_csv(root/'data/per_condition.csv');audit=[];subsets=[]
    for g in groups:
        r=[r for r in frames if r['condition_id']==g['condition_id']]
        ids=np.array([int(re.search(r'frame_(\d+)',r['frame_id'],re.I)[1]) for r in r]);state=np.array([int(r['state_score']) for r in r]);pc=np.array([float(r['PC1']) for r in r])
        d=dict(condition_id=g['condition_id'],N=len(r),distinct_frame_numbers=len(np.unique(ids)),rho_state=rho(ids,state),rho_PC1=rho(ids,pc))
        if len(np.unique(ids))>=3:
            for k,part in enumerate(np.array_split(np.unique(ids),3),1):
                sel=np.isin(ids,part);subsets.append(dict(condition_id=g['condition_id'],subset=k,N=int(sel.sum()),S_mean=float(state[sel].mean()),PC1_mean=float(pc[sel].mean())))
        audit.append(d)
    large=[r for r in audit if r['N']>=30];evaluable=[r for r in large if r['rho_state'] is not None];strong=[r for r in evaluable if abs(r['rho_state'])>.4]
    assert len(large)==30 and len(evaluable)==28 and len(strong)==3
    identifier_ref=next(r for r in audit if r['condition_id']=='e-2.5_785v');assert identifier_ref['N']==173 and identifier_ref['distinct_frame_numbers']==1
    eligible=read_csv(root/'data/auxiliary/v49_eligibility.csv');clean=read_csv(root/'data/auxiliary/v49_clean_review.csv');decisions=read_csv(root/'data/auxiliary/v47_review.csv')
    assert len(decisions)==538 and len(clean)==516 and sum(int(r['eligible']) for r in eligible)==516
    keep={(r['delay'],r['file']):r for r in eligible if int(r['eligible'])};assert len(keep)==len(clean)
    delay=[]
    for r in clean:
        assert keep[r['delay'],r['file']]['sha256']==r['sha256']
        assert (float(r['screen_score'])>=.20)==(r['review']!='-')
    expected={5:(130,14,1,10,0,3,666,955),10:(219,34,7,23,2,2,381,1326),15:(167,27,6,10,6,5,440,996)}
    for t in [5,10,15]:
        rr=[r for r in clean if int(re.match(r'\d+',r['delay'])[0])==t];counts=[sum(r['review']==k for r in rr) for k in 'LRBU'];ys=[int(r['candidate_row']) for r in rr if r['review'] in 'LRB']
        actual=(len(rr),sum(counts),*counts,min(ys),max(ys));assert actual==expected[t],(t,actual)
        delay.append(dict(delay_us=t,eligible=len(rr),screened=sum(counts),L=counts[0],R=counts[1],B=counts[2],U=counts[3],row_min=min(ys),row_max=max(ys)))
    write_csv(out/'identifier_checks.csv',audit);write_csv(out/'identifier_subsets.csv',subsets);write_csv(out/'delay_selection.csv',delay)
    report=dict(identifier_large_conditions=30,identifier_evaluable_conditions=28,strong_state_identifier_correlations=strong,
                independent_delay_inventory=538,independent_delay_retained=516,delay_table_reproduced=True,
                scope='Derived from frozen current survey labels and archived delay decisions, not a repeat manual classification or a new raw-image screen')
    save_json(out/'supplement_checks.json',report);print(json.dumps(report,indent=2));return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--output-dir',type=Path)
    a=p.parse_args();run(a.root.resolve(),a.output_dir or a.root/'results/supplement_check')
