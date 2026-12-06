"""Independent 3D, single-phase acoustic sensitivity to refracted heat sources.

Boundary p'=0 on the cylinder and distant axial ends. Uses z-factorization
of the saved optical source after explicitly checking the saved yz slice.
Only writes into this research directory. No cavitation or interface motion.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OPTICS = HERE.parent / "optics"
sys.path.insert(0, str(OPTICS))
from acoustic_response_control import project_heat
from ray_geometry import N_ETOH, R

FIELD = ROOT / "outputs/PRF_R6GJET_v29_连续分页优化_20261107/LaTeX/model/results/fields_c1e-04_dx3_dz6_dt0.3.npz"
TRACE_DIR = ROOT / "outputs/PRF_R6GJET_v29_连续分页优化_20261107/LaTeX/model/results"
C = 1160.0
GAMMA = 1.12e-3 * C*C / 2440.0
WIDTH = 1e-3
PULSE = 6e-9
AXIAL_SPAN = 240e-6
TIMES = (50, 75, 90, 100, 115)


def update(prev, now, dest, mask, a, b, source):
    core=now[1:-1,1:-1,1:-1]
    dst=dest[1:-1,1:-1,1:-1]
    np.subtract(2*core,prev[1:-1,1:-1,1:-1],out=dst)
    dst += a*(now[2:,1:-1,1:-1]+now[:-2,1:-1,1:-1]
              +now[1:-1,2:,1:-1]+now[1:-1,:-2,1:-1]-4*core)
    dst += b*(now[1:-1,1:-1,2:]+now[1:-1,1:-1,:-2]-2*core)
    dst += source[1:-1,1:-1,1:-1]
    dst *= mask[1:-1,1:-1,None]


def acoustic(q, h, dz, dt, limit_ns=125):
    """Top-hat rate for q(x,y,z) in J/m3, V29 equation's H^n-H^(n-1)."""
    nx, ny, nz = q.shape
    radius = (np.arange(nx)-nx//2)*h
    mask = (radius[:,None]**2 + radius[None,:]**2) <= R*R
    assert nx==ny and nz%2==1 and nx%2==1
    assert C*dt*np.sqrt(2/h**2+1/dz**2)<1
    pulse_steps = round(PULSE/dt)
    assert abs(pulse_steps*dt-PULSE) < 1e-15
    steps = round(limit_ns*1e-9/dt)
    prev=np.zeros_like(q,dtype=np.float32)
    now=np.zeros_like(prev)
    nxt=np.zeros_like(prev)
    src=np.asarray((GAMMA*dt/PULSE)*q,dtype=np.float32)
    zero=np.zeros_like(src)
    times=np.arange(steps+1)*dt*1e9
    center=np.empty(steps+1)
    center[0]=0
    fields={}
    at={round(t*1e-9/dt):t for t in TIMES}
    assert all(abs(k*dt*1e9-t)<.16 for k,t in at.items())
    a=(C*dt/h)**2
    b=(C*dt/dz)**2
    for k in range(1,steps+1):
        drive=src if k==1 else (-src if k==pulse_steps+1 else zero)
        update(prev,now,nxt,mask,a,b,drive)
        prev,now,nxt=now,nxt,prev
        center[k]=now[nx//2,ny//2,nz//2]/1e6
        if k in at:
            fields[str(at[k])]=(now[:,:,nz//2]/1e6).copy()
    return times,center,fields


def diagnostics(refr,baseline,coord):
    x,y=np.meshgrid(coord,coord,indexing="ij")
    interior=x*x+y*y<(.85*R)**2
    aa=refr[interior].astype(float)
    bb=baseline[interior].astype(float)
    return {"relative_L2":float(np.linalg.norm(aa-bb)/np.linalg.norm(bb)),
            "correlation":float(np.corrcoef(aa,bb)[0,1]),
            "negative_fraction_straight":float(np.mean(bb<0)),
            "negative_fraction_refracted":float(np.mean(aa<0))}


def main():
    result={"source_sha256_h3":hashlib.sha256(FIELD.read_bytes()).hexdigest(),
            "z_profile":"exp(-2 z^2 / w^2), w=1 mm, truncated at z=+/-240um; no end return to center before 125ns",
            "model":"linear single-phase 3D pressure wave, 6ns top-hat, p=0 cylinder and z ends; no cavitation, 2D heat slices extruded with measured separability check",
            "grids":{}}
    for h_um,dz_um,dt_ns,rays,ds_um,opt_dt in ((3.,6.,.3,96,2.,.3),(2.,4.,.3,192,1.,.15),(2.,4.,.25,192,1.,.15)):
        field_file=TRACE_DIR/f"fields_c1e-04_dx{h_um:g}_dz{dz_um:g}_dt0.3.npz"
        with np.load(field_file) as data:
            x0=data["x_um"]*1e-6
            y0=data["y_um"]*1e-6
            z0=data["z_um"]*1e-6
            q0=data["heat_xy_J_m3"].astype(float)
            yz0=data["heat_yz_J_m3"].astype(float)
        separability=float(np.linalg.norm(q0[len(x0)//2,:,None]*np.exp(-2*(z0[None,:]/WIDTH)**2)-yz0)
                           /np.linalg.norm(yz0))
        reference=RegularGridInterpolator((x0,y0),q0,bounds_error=False,fill_value=0)
        h,dz,dt=h_um*1e-6,dz_um*1e-6,dt_ns*1e-9
        key=f"h{h_um:g}_dz{dz_um:g}_dt{dt_ns:g}"
        x,qs,sm=project_heat(1e-4,1.,1.,h_um,rays,ds_um,opt_dt,smoothing_um=2.4)
        xr,qr,rm=project_heat(1e-4,N_ETOH,.5,h_um,rays,ds_um,opt_dt,smoothing_um=2.4)
        assert np.array_equal(x,xr)
        xx,yy=np.meshgrid(x,x,indexing='ij')
        ref2d=reference(np.stack((xx,yy),axis=-1))*(xx*xx+yy*yy<R*R)
        ref2d*=float(qs.sum())/float(ref2d.sum())
        qr*=float(qs.sum())/float(qr.sum())
        assert abs(float(qr.sum()/qs.sum())-1)<1e-12
        nz=2*round(AXIAL_SPAN/dz)+1
        z=(np.arange(nz)-nz//2)*dz
        factor=np.exp(-2*(z/WIDTH)**2)
        source_arrays={name:np.asarray(qxy[:,:,None]*factor[None,None,:],dtype=np.float32)
                       for name,qxy in (("saved_straight",ref2d),
                                        ("projected_straight",qs),
                                        ("refracted_matched",qr))}
        run={"grid_shape":list(source_arrays["saved_straight"].shape),
             "saved_source_sha256":hashlib.sha256(field_file.read_bytes()).hexdigest(),
             "saved_yz_factorization_relative_L2":separability,
             "CFL":float(C*dt*np.sqrt(2/h**2+1/dz**2)),
             "optics":{"rays":rays,"ds_um":ds_um,"dt_ns":opt_dt,
                       "saved_source_midplane_J_per_m":float(ref2d.sum()*h*h),
                       "straight_source_midplane_J_per_m":sm["input_J_per_m"],
                       "refracted_native_midplane_J_per_m":rm["input_J_per_m"],
                       "matched_refracted_midplane_J_per_m":float(qr.sum()*h*h),
                       "source_centroids_y_over_R":{"straight":sm["projected_smoothed_centroid_y_over_R"],
                                                    "refracted":rm["projected_smoothed_centroid_y_over_R"]}},
             "comparisons":{}}
        traces={}
        fields={}
        for name,q in source_arrays.items():
            tt,cc,ff=acoustic(q,h,dz,dt)
            traces[name]=cc
            fields[name]=ff
            print(key,name,"p90",float(np.interp(90,tt,cc)),flush=True)
        run["comparisons"]["projected_vs_saved"]={t:diagnostics(fields["projected_straight"][str(t)],
                                                 fields["saved_straight"][str(t)],x) for t in TIMES}
        run["comparisons"]["refracted_vs_projected_equal_heat"]={t:diagnostics(fields["refracted_matched"][str(t)],
                                                 fields["projected_straight"][str(t)],x) for t in TIMES}
        trace_file=TRACE_DIR/f"trace_c1e-04_dx{h_um:g}_dz{dz_um:g}_dt0.3.csv"
        trace=np.loadtxt(trace_file,delimiter=",",skiprows=1)
        v29_center=np.interp(tt,trace[:,0],trace[:,1])
        tmask=(tt>=10)&(tt<=115)
        run["comparison_with_V29_baseline_trace"]={
            "reference_trace_sha256":hashlib.sha256(trace_file.read_bytes()).hexdigest(),
            "reference_dt_ns":.3,
            "max_abs_deviation_MPa_10_115ns":float(np.max(np.abs(traces["saved_straight"][tmask]-v29_center[tmask]))),
            "relative_L2_10_115ns":float(np.linalg.norm(traces["saved_straight"][tmask]-v29_center[tmask])/
                                         np.linalg.norm(v29_center[tmask])),
            "p90_model_MPa":float(np.interp(90,tt,traces["saved_straight"])),
            "p90_V29_MPa":float(np.interp(90,tt,v29_center))}
        result["grids"][key]=run
        np.savez_compressed(HERE/f"threeD_{key}.npz",t_ns=tt,coord_um=x*1e6,
                            **{f"center_{name}_MPa":cc for name,cc in traces.items()},
                            **{f"p{t}_{name}_MPa":f[str(t)] for name,f in fields.items() for t in TIMES})
        del source_arrays,traces,fields
    (HERE/"three_dimensional_source_control.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
