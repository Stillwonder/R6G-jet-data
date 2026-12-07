"""Re-extract current axis/mask features from six examples, or all original frames.
With --raw-root, filenames must be RAW/condition_id/frame_id. Labels are immutable.
"""
from pathlib import Path
import argparse,hashlib
import numpy as np
from PIL import Image
from common import ROOT,read_csv,write_csv,save_json
from axis_features import axis,features

def run(root,out,raw_root=None):
    rows=read_csv(root/'data/per_frame.csv');records=[];errors=[]
    for r in rows:
        if raw_root is None and not int(r['raw_image_included']):continue
        p=(raw_root/r['condition_id']/r['frame_id']) if raw_root else root/r['example_path']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==r['image_sha256'],p
        a=np.array(Image.open(p).convert('L'))[:-100]
        inter,slope,n,err,span,_=axis(a,int(float(r['axis_seed_legacy_px'])))
        line=inter+slope*np.arange(len(a));vals=features(a,line)
        offset={'Ba_axis_minus2px':features(a,line,-2)['Ba'],'Ba_axis_plus2px':features(a,line,2)['Ba']}
        pairs=dict(a='a',ell='ell_um',ns='ns',nc='nc',al='area_left_px',ar='area_right_px',left='span_left_px',right='span_right_px',Ba='Ba',Bl='Bl')
        for k,col in pairs.items():
            if vals[k]=='' or r[col]=='':assert vals[k]==r[col],(p,k)
            else:errors.append(abs(float(vals[k])-float(r[col])))
        for k,value in offset.items():
            if value=='' or r[k]=='':assert value==r[k]
            else:errors.append(abs(float(value)-float(r[k])))
        assert abs(inter-float(r['axis_intercept_px']))<1e-10
        assert abs(slope-float(r['axis_slope_px_per_row']))<1e-12
        roi,mask,_,_=features(a,line,overlay=True)
        out.mkdir(parents=True,exist_ok=True)
        key=f"{r['row_index']}_{r['state_label']}";Image.fromarray(mask.astype('uint8')*255).save(out/f'{key}_mask.png')
        im=np.stack([roi]*3,axis=-1);im[mask]=(0.5*im[mask]+np.array([120,65,0])).clip(0,255).astype('uint8');Image.fromarray(im).save(out/f'{key}_derived_overlay.png')
        records.append(dict(condition_id=r['condition_id'],frame_id=r['frame_id'],axis_intercept_px=inter,axis_slope_px_per_row=slope,**vals))
    assert records,'No raw images selected'
    assert max(errors,default=0)<1e-9,max(errors)
    write_csv(out/'reextracted.csv',records)
    report=dict(frames_reextracted=len(records),raw_mode='full provided set' if raw_root else 'six bundled originals only',
                max_feature_difference=max(errors,default=0),image_hashes_match=True,state_labels_not_reassigned=True)
    save_json(out/'image_checks.json',report);print(report);return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--output-dir',type=Path);p.add_argument('--raw-root',type=Path)
    a=p.parse_args();run(a.root.resolve(),a.output_dir or a.root/'results/example_check',a.raw_root)
