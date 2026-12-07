"""Continuous tensile weights and equal-heat temporal-profile sensitivity.

The Gaussian FWHM is 6 ns and its center is 3 ns, matching the rectangular
pulse centroid. Time zero is the Gaussian's leading half-maximum, not onset of
its infinite support. We initialize at -15 ns and check equal deposited heat.
"""
import json
import sys
from pathlib import Path

if __name__ == '__main__' and (Path(__file__).resolve().parent/'archive/index.json').exists():
    raise SystemExit('Use python model/run.py --output-dir NEW_FOLDER --driver continuous_acoustics to restore data and run this driver.')

import numpy as np

MODEL=Path(__file__).resolve().parent
sys.path.insert(0,str(MODEL/"core"))
from three_dimensional_source_control import update,C,GAMMA
from acoustic_response_control import project_heat
R=96.5e-6


def run(c,h_um=2.,profile="rectangle"):
    tag=f"v34_acoustic_c{c:.0e}_h{h_um:g}_{profile}"
    path=MODEL/"results"/f"{tag}.npz"
    if path.exists():return json.loads(path.with_suffix(".json").read_text())
    h=h_um*1e-6;dz=2*h;dt=.25e-9
    if h_um==2:
        source=MODEL/"results"/f"c{c:.0e}_h2_dz4_dt0.25_s2.4_j0.5.npz"
        with np.load(source) as data:x=data["coord_um"]*1e-6;qxy=data["q_J_m3"].copy();old50=data["p50_MPa"].copy()
    else:x,qxy,_=project_heat(c,1.36,.5,h_um,192,1.,.15,smoothing_um=2.4)
    z=(np.arange(2*round(240e-6/dz)+1)-round(240e-6/dz))*dz
    q=np.asarray(qxy[:,:,None]*np.exp(-2*(z[None,None,:]/1e-3)**2),np.float32)
    nx=len(x);nz=len(z);xx,yy=np.meshgrid(x,x,indexing="ij")
    mask=xx*xx+yy*yy<=R*R;inner=xx*xx+yy*yy<(.85*R)**2
    pstar=GAMMA*qxy.sum()*h*h/(np.pi*R*R)/1e6
    start=-15.;end=125.;t=np.arange(round((end-start)/.25)+1)*.25+start
    if profile=="rectangle":g=((t[:-1]>=0)&(t[:-1]<6)).astype(float)/(6e-9)
    else:
        sigma=6/(2*np.sqrt(2*np.log(2)))
        # Midpoint temporal quadrature preserves the Gaussian centroid and heat.
        g=np.exp(-.5*((t[:-1]+.125-3)/sigma)**2)
        g/=g.sum()*dt
    heat_integral=float(g.sum()*dt);assert abs(heat_integral-1)<1e-12
    prev=np.zeros_like(q);now=np.zeros_like(q);nxt=np.zeros_like(q)
    trace=[];F=[];sample=[];snapshots={};previous_g=0.
    for k,current_g in enumerate(g,1):
        drive=np.asarray(GAMMA*dt*(current_g-previous_g)*q,np.float32)
        update(prev,now,nxt,mask,(C*dt/h)**2,(C*dt/dz)**2,drive)
        prev,now,nxt=now,nxt,prev;previous_g=current_g
        time=t[k]
        trace.append(float(now[nx//2,nx//2,nz//2]/1e6))
        if time>=6 and abs(time-round(time))<1e-8:
            field=now[:,:,nz//2]/1e6;tension=np.maximum(-field,0)*inner
            den=float(tension.sum())
            value=float(tension[yy>0].sum()/den) if den/inner.sum()/pstar>1e-6 else np.nan
            sample.append(time);F.append(value)
        if time in (6,50,90,95,115,120):snapshots[f"p{int(time)}_MPa"]=(now[:,:,nz//2]/1e6).copy()
    trace=np.array(trace);at=t[1:];selected=(at>=60)&(at<=115)
    minimum_index=np.flatnonzero(selected)[np.argmin(trace[selected])]
    meta={"tag":tag,"c":c,"h_um":h_um,"dy_um":h_um,"dz_um":2*h_um,"dt_ns":.25,"profile":profile,
          "temporal_heat_integral":heat_integral,"gaussian_centroid_ns":3,"time_convention":"rectangular onset / leading Gaussian FWHM edge",
          "center_min_60_115ns_MPa":float(trace[minimum_index]),"center_min_time_ns":float(at[minimum_index]),
          "Fplus50":float(np.interp(50,sample,F)),"pstar_MPa":pstar,"grid_shape":list(q.shape)}
    if h_um==2 and profile=="rectangle":
        residual=float(np.linalg.norm((snapshots["p50_MPa"]-old50)[inner])/np.linalg.norm(old50[inner]));assert residual<1e-5
        meta["relativeL2_to_saved50"]=residual
    np.savez_compressed(path,x_um=x*1e6,t_ns=at,center_MPa=trace,F_t_ns=sample,Fplus=F,**snapshots)
    path.with_suffix(".json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(json.dumps(meta),flush=True)
    return meta


if __name__=="__main__":
    results=[run(c) for c in (1e-5,1e-4,1e-3)]
    results.extend(run(1e-4,h,p) for h in (3.,2.,1.5) for p in ("rectangle","Gaussian"))
    (MODEL/"results/v34_temporal_checks.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
