"""Recheck paper scalars from archived arrays; optionally recompute one 3D case.
No multiphase evolution, pressure measurement, or full-model validation is implied.
"""
from pathlib import Path
import argparse,sys,json
import numpy as np
from common import ROOT,save_json

def run(root,out,fresh=False):
    out=out.resolve();out.mkdir(parents=True,exist_ok=True);radius=96.5e-6;gamma=1.12e-3*1160**2/2440;cases=[]
    for c in [1e-5,1e-4,1e-3]:
        p=root/'model/results'/f'c{c:.0e}_h2_dz4_dt0.25_s2.4_j0.5.npz';meta=json.loads(p.with_suffix('.json').read_text())
        with np.load(p) as d:
            x=d['coord_um']*1e-6;h=x[1]-x[0];xx,yy=np.meshgrid(x,x,indexing='ij');mask=xx**2+yy**2<radius**2;inner=xx**2+yy**2<(.85*radius)**2
            q=d['q_J_m3'];heat=q.sum()*h*h;centroid=(q*yy).sum()*h*h/(radius*heat);pressure=d['p50_MPa'];tension=np.maximum(-pressure,0)*inner
            f=float(tension[yy>0].sum()/tension.sum());peak=float((q/(789*2440))[mask].max())
            assert abs(heat/meta['input_J_per_m']-1)<1e-10
            assert abs(centroid-meta['projected_smoothed_centroid_y_over_R'])<1e-10
            assert abs(f-meta['metrics']['50']['downstream_half_tensile_weight_fraction'])<1e-6
            cases.append(dict(c_mol_L=c,heat_J_per_m=float(heat),heat_centroid_y_over_R=float(centroid),transmitted_heat_fraction=float(q[yy>0].sum()/q.sum()),
                              peak_constant_property_temperature_rise_K=peak,pstar_MPa=float(gamma*heat/(np.pi*radius**2)/1e6),Fplus50=f))
    with np.load(root/'model/inputs/acoustics/threeD_h2_dz4_dt0.25.npz') as d:
        x=d['coord_um'];xx,yy=np.meshgrid(x,x,indexing='ij');inside=xx**2+yy**2<(.85*96.5)**2
        a=d['p50_refracted_matched_MPa'].astype(float);b=d['p50_projected_straight_MPa'].astype(float);l2=float(np.linalg.norm((a-b)[inside])/np.linalg.norm(b[inside]));assert abs(l2-.7761055641583378)<1e-10
    report=dict(archived_cases=cases,equal_heat_pressure_relative_L2=l2,fresh_simulation_executed=False,
                scope='recomputed integrals from archived sources and pressure slices; no validation against nanosecond measurements')
    if fresh:
        sys.path.insert(0,str(root/'model'));import compute_sources
        compute_sources.HERE=out/'fresh_case';(compute_sources.HERE/'results').mkdir(parents=True,exist_ok=True)
        # Avoid treating a previous output as a new physical execution.
        assert not any((compute_sources.HERE/'results').glob('*.npz')),'Choose a new empty output directory for --fresh-case'
        compute_sources.run_case(1e-4,2.,4.,.25)
        name='c1e-04_h2_dz4_dt0.25_s2.4_j0.5.npz'
        with np.load(root/'model/results'/name) as old,np.load(compute_sources.HERE/'results'/name) as new:
            residuals={k:float(np.linalg.norm(new[k]-old[k])/max(np.linalg.norm(old[k]),1e-30)) for k in ['q_J_m3','p50_MPa','center_MPa']}
        assert max(residuals.values())<1e-5,residuals
        report.update(fresh_simulation_executed=True,fresh_case='c=1e-4 mol/L; 15 mJ; 2/4 um grid; 0.25 ns',fresh_relative_L2=residuals)
    save_json(out/'model_checks.json',report);print(json.dumps(report,indent=2));return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--output-dir',type=Path);p.add_argument('--fresh-case',action='store_true')
    a=p.parse_args();run(a.root.resolve(),a.output_dir or a.root/'results/model_check',a.fresh_case)
