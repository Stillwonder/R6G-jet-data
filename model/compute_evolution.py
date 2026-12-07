"""Extend saved V32 refracted sources for long-axis xy/yz snapshots.

The cylinder is stationary, single phase, pressure releasing. No bubbles or
interface motion are simulated. Sources, pulse and resolution match V32.
"""
import json
import sys
from pathlib import Path

if __name__ == '__main__' and (Path(__file__).resolve().parent/'archive/index.json').exists():
    raise SystemExit('Use python model/run.py --output-dir NEW_FOLDER --driver compute_evolution to restore data and run this driver.')

import numpy as np

MODEL=Path(__file__).resolve().parent
SOURCE=MODEL.parent
sys.path.insert(0,str(MODEL/"core"))
from three_dimensional_source_control import update,C,GAMMA


def run(c):
    target=MODEL/"results"/f"v33_evolution_c{c:.0e}.npz"
    h=2e-6;dz=4e-6;dt=.25e-9;pulse=6e-9
    sourcefile=MODEL/"results"/f"c{c:.0e}_h2_dz4_dt0.25_s2.4_j0.5.npz"
    meta=json.loads(sourcefile.with_suffix(".json").read_text())
    with np.load(sourcefile) as data:
        x=data["coord_um"]*1e-6
        qxy=data["q_J_m3"]
        old50=data["p50_MPa"].copy()
    z=np.arange(-300,301)*dz
    q=np.asarray(qxy[:,:,None]*np.exp(-2*(z[None,None,:]/1e-3)**2),dtype=np.float32)
    n=len(x);nz=len(z)
    xx,yy=np.meshgrid(x,x,indexing="ij")
    mask=xx*xx+yy*yy<=(96.5e-6)**2
    prev=np.zeros_like(q);now=np.zeros_like(q);nxt=np.zeros_like(q)
    src=np.asarray(GAMMA*dt/pulse*q,dtype=np.float32)
    zero=np.zeros_like(src)
    snapshot_steps={round(t*1e-9/dt):t for t in (6,50,95)}
    count=max(snapshot_steps)
    saved={};tt=np.arange(count+1)*dt*1e9;center=np.zeros(count+1)
    for k in range(1,count+1):
        drive=src if k==1 else (-src if k==round(pulse/dt)+1 else zero)
        update(prev,now,nxt,mask,(C*dt/h)**2,(C*dt/dz)**2,drive)
        prev,now,nxt=now,nxt,prev
        center[k]=now[n//2,n//2,nz//2]/1e6
        if k in snapshot_steps:
            t=snapshot_steps[k]
            saved[f"p{t}_xy_MPa"]=now[:,:,nz//2].copy()/1e6
            saved[f"p{t}_yz_MPa"]=now[n//2,:,:].copy()/1e6
            print(c,t,"snapshot stored",flush=True)
    interior=xx*xx+yy*yy<(.85*96.5e-6)**2
    residual=float(np.linalg.norm((saved["p50_xy_MPa"]-old50)[interior])/
                   np.linalg.norm(old50[interior]))
    assert residual<1e-5,residual
    np.savez_compressed(target,x_um=x*1e6,z_um=z*1e6,qxy_J_m3=qxy,
                        t_ns=tt,center_MPa=center,**saved)
    result={"concentration_mol_L":c,"h_um":2,"dz_um":4,"dt_ns":.25,
            "grid_shape":list(q.shape),"snapshot_ns":[6,50,95],
            "axial_halfspan_um":1200,"end_to_center_ns":1200e-6/C*1e9,
            "pstar_MPa":meta["pstar_MPa"],"CFL":C*dt*np.sqrt(2/h**2+1/dz**2),
            "relative_L2_v32_midplane_50ns":residual,
            "source_model":"V32 saved refracted q, Gaussian axial extension, 6 ns top-hat heat rate",
            "physics":"3D linear single-phase acoustic loading with fixed pressure-release cylinder"}
    target.with_suffix(".json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result


if __name__=="__main__":
    print(json.dumps([run(1e-4),run(1e-3)],indent=2))
