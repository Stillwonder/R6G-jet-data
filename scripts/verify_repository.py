"""Verify checksums and current processed data. Does not rerun full simulations."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from common import ROOT,read_csv,project,save_json

def run(root,out):
    checked=0
    for line in (root/'CHECKSUMS.sha256').read_text().splitlines():
        digest,name=line.split('  ',1);p=root/name
        assert p.is_file(),name
        assert hashlib.sha256(p.read_bytes()).hexdigest()==digest,name
        checked+=1
    rows=read_csv(root/'data/per_frame.csv');groups=read_csv(root/'data/per_condition.csv');assert len(rows)==3027 and len(groups)==32
    assert len({(r['condition_id'],r['frame_id']) for r in rows})==3027
    assert max(abs(project(rows,root)-np.array([float(r['PC1']) for r in rows])))<1e-10
    for g in groups:
        rr=[r for r in rows if r['condition_id']==g['condition_id']]
        assert len(rr)==int(g['n_frames'])
        assert sum(int(g[f'S{k}_count']) for k in range(6))==len(rr)
        assert sum(int(r['mask_active']) for r in rr)==int(g['n_active'])
    for r in rows:
        a,b=float(r['area_left_px']),float(r['area_right_px']);assert int(r['mask_active'])==int(a+b>0)
        assert abs(float(r['a'])-(a+b)/(int(r['roi_width_px'])*int(r['roi_height_px'])))<1e-14
        assert abs(float(r['ell_um'])-5.64*max(float(r['span_left_px']),float(r['span_right_px'])))<1e-10
        if a+b>0:assert abs(float(r['Ba'])-b/(a+b))<1e-14
        else:assert r['Ba']==r['Bl']==''
    refs=read_csv(root/'metadata/figure_map.csv');assert len(refs)==23
    for r in refs:assert hashlib.sha256((root/r['archive_path']).read_bytes()).hexdigest()==r['sha256']
    # Opening every distributed current numeric archive catches truncation/invalid NPZ.
    arrays=0
    for p in (root/'model').rglob('*.npz'):
        with np.load(p,allow_pickle=False) as z:
            for k in z.files:
                a=z[k];assert a.dtype!=object,(p,k)
        arrays+=1
    report=dict(status='passed',checksum_files=checked,frames=3027,conditions=32,reference_figures=23,numeric_npz_opened=arrays,
        scope='integrity, schema, stored-feature and PCA consistency; not an experimental or full-simulation validation')
    save_json(out,report);print(report);return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--output',type=Path)
    a=p.parse_args();run(a.root.resolve(),a.output or a.root/'results/integrity_check.json')
