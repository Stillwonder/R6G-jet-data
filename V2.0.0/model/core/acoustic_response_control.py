"""2D acoustic response to matched straight and refracted V29-like heat sources.

All outputs live next to this script. This is an exploratory midplane, linear,
single-phase source sensitivity test, NOT a cavitation or ejection prediction.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.ndimage import gaussian_filter

from nonlinear_ray_control import one_ray
from ray_geometry import N_ETOH, R

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
V29 = ROOT / "outputs/PRF_R6GJET_v29_连续分页优化_20261107/LaTeX/model/results/fields_c1e-04_dx3_dz6_dt0.3.npz"
CS = 1160.
GAMMA = 1.12e-3 * CS**2 / 2440.
TAU_NS = 6.


def project_heat(concentration, n, floor, resolution_um, rays, source_step_um,
                 source_dt_ns, smoothing_um=None):
    """CIC projection of ray segment energies; return q in J/m^3 and metadata."""
    h = resolution_um * 1e-6
    cells = 2*int(np.ceil(R/h))+3
    coord = (np.arange(cells)-cells//2)*h
    grid = np.zeros((cells,cells), dtype=np.float64)
    X, Y = np.meshgrid(coord,coord,indexing="ij")
    mask = (X*X+Y*Y)<R*R
    quad_x, quad_w = leggauss(rays)
    total_ray_energy = 0.
    weighted_x = 0.
    weighted_y = 0.
    reassigned_edge_energy = 0.
    for u,w in zip(quad_x,quad_w):
        _, heat, _, xx, yy, _ = one_ray(u,concentration,n,w,
                                       source_step_um*1e-6,source_dt_ns*1e-9,floor)
        total_ray_energy += float(heat.sum())
        weighted_x += float(np.dot(heat,xx))
        weighted_y += float(np.dot(heat,yy))
        px = (xx*R-coord[0])/h
        py = (yy*R-coord[0])/h
        i = np.floor(px).astype(int)
        j = np.floor(py).astype(int)
        fx = px-i
        fy = py-j
        assert np.all((i>=0)&(i+1<cells)&(j>=0)&(j+1<cells))
        weights = np.stack(((1-fx)*(1-fy),fx*(1-fy),(1-fx)*fy,fx*fy),axis=1)
        ids = np.stack((np.stack((i,j),axis=1),
                        np.stack((i+1,j),axis=1),
                        np.stack((i,j+1),axis=1),
                        np.stack((i+1,j+1),axis=1)),axis=1)
        valid=np.stack(tuple(mask[ids[:,k,0],ids[:,k,1]] for k in range(4)),axis=1)
        weights *= valid
        norm=weights.sum(axis=1)
        if np.any(norm<=0):
            raise AssertionError("All CIC corners outside disk: source-grid mismatch")
        reassigned_edge_energy += float(np.dot(heat,1-norm))
        weights /= norm[:,None]
        for k in range(4):
            np.add.at(grid,(ids[:,k,0],ids[:,k,1]),heat*weights[:,k])
    deposited = float(grid.sum())
    assert abs(deposited/total_ray_energy-1) < 1e-11
    old_centroid = weighted_y/total_ray_energy
    # Smooth only at one acoustic grid-cell scale to avoid pathological
    # discrete caustic spikes. This is an additional model choice.
    smoothing_cells = 0.8 if smoothing_um is None else smoothing_um/resolution_um
    if smoothing_cells > 0:
        grid = gaussian_filter(grid,smoothing_cells,mode="constant")*mask
    grid *= total_ray_energy/float(grid.sum())
    q = grid/h**2
    projected_centroid = float(np.sum(q*Y)*h*h/(total_ray_energy*R))
    return coord, q, {
        "input_J_per_m":total_ray_energy,
        "raw_ray_centroid_y_over_R":old_centroid,
        "projected_smoothed_centroid_y_over_R":projected_centroid,
        "edge_reassigned_fraction":reassigned_edge_energy/total_ray_energy,
        "projection_energy_relative_residual":float(q.sum()*h*h/total_ray_energy-1),
        "smoothing_um":smoothing_cells*resolution_um,
    }


def pressure_run(coord, q, dt_ns=0.2, tmax_ns=135):
    h=coord[1]-coord[0]
    dt=dt_ns*1e-9
    factor=(CS*dt/h)**2
    assert np.sqrt(2*factor)<1
    x,y=np.meshgrid(coord,coord,indexing="ij")
    mask=(x*x+y*y)<R*R
    interior = mask & ((x*x+y*y)<(.85*R)**2)
    initial=(GAMMA*q).astype(np.float64)
    # Same central-difference initialization used in earlier boundary control.
    previous=initial.copy()
    previous[1:-1,1:-1]+=.5*factor*(initial[2:,1:-1]+initial[:-2,1:-1]
                                  +initial[1:-1,2:]+initial[1:-1,:-2]
                                  -4*initial[1:-1,1:-1])
    previous[~mask]=0.
    current=initial.copy()
    nxt=np.zeros_like(current)
    pulse_steps=int(np.rint(TAU_NS/dt_ns))
    steps=int(np.rint(tmax_ns/dt_ns))
    assert abs(pulse_steps*dt_ns-TAU_NS)<1e-9
    # Continuous-time top-hat is approximated by a trailing rectangular
    # average of instantaneous pressure maps; convergence is tested in dt.
    queue=np.zeros((pulse_steps,)+q.shape)
    running=np.zeros_like(current)
    metrics={}
    snapshots={}
    targets=(50.,75.,90.,100.,120.)
    target_indices={int(round(t/dt_ns)):t for t in targets}
    for step in range(steps+1):
        slot=step%pulse_steps
        running += current-queue[slot]
        queue[slot] = current
        if step in target_indices:
            age=target_indices[step]
            wave=running/min(step+1,pulse_steps)
            negative=(wave<0)&interior
            count=int(negative.sum())
            # Area centroid is based on sign only; not on an untrusted peak.
            area_centroid=float(np.mean(y[negative])/R) if count else None
            metrics[str(int(age))]={
                "negative_fraction_r_lt_0p85R":count/int(interior.sum()),
                "negative_area_y_centroid_over_R":area_centroid,
                "central_p_MPa":float(wave[len(coord)//2,len(coord)//2]/1e6),
            }
            snapshots[str(int(age))]=(wave/1e6).astype(np.float32).copy()
        if step==steps:
            break
        nxt.fill(0.)
        nxt[1:-1,1:-1] = (2*current[1:-1,1:-1]-previous[1:-1,1:-1]
                          +factor*(current[2:,1:-1]+current[:-2,1:-1]
                                  +current[1:-1,2:]+current[1:-1,:-2]
                                  -4*current[1:-1,1:-1]))
        nxt[~mask]=0.
        previous,current,nxt=current,nxt,previous
    return metrics, snapshots


def main():
    with np.load(V29) as f:
        x_um=f["x_um"]
        y_um=f["y_um"]
        heat=f["heat_xy_J_m3"].astype(np.float64)
        reference_E=float(heat.sum()*(x_um[1]-x_um[0])*(y_um[1]-y_um[0])*1e-12)
    reference_y=float(np.dot(heat.sum(axis=0),y_um)/heat.sum()/R*1e-6)
    out={"V29_source_sha256":hashlib.sha256(V29.read_bytes()).hexdigest(),
         "V29_midplane_J_per_m":reference_E,
         "V29_midplane_y_centroid_over_R":reference_y,
         "model":"2D instant spatial heat with 6 ns top-hat acoustic convolution; zero-pressure disk; no cavitation, axial propagation, or physical caustic field",
         "concentration_mol_L":1e-4,
         "cases":{}}
    for h,dt,rays,ds,optdt in ((3.,.3,96,2.,.3),(2.,.2,192,1.,.15)):
        entry={}
        shapes={}
        for name,n,floor in (("straight",1.,1.),("refracted",N_ETOH,.5)):
            coord,q,source_info=project_heat(1e-4,n,floor,h,rays,ds,optdt)
            entry[name]={"source":source_info}
            shapes[name]=(coord,q)
        if h==3. and abs(entry["straight"]["source"]["input_J_per_m"]/reference_E-1)>.001:
            raise AssertionError("straight ray heat fails V29 source baseline")
        for normalizing in ("native_energy","matched_energy"):
            refE=entry["straight"]["source"]["input_J_per_m"]
            for name in ("straight","refracted"):
                coord,q=shapes[name]
                q=(q if normalizing=="native_energy" else q*(refE/entry[name]["source"]["input_J_per_m"]))
                result,field=pressure_run(coord,q,dt_ns=dt)
                entry[name][normalizing] = result
                if h==2. and normalizing=="matched_energy":
                    np.savez_compressed(HERE/f"acoustic_{name}_{normalizing}.npz",
                                        x_um=coord*1e6,source_J_m3=q,
                                        **{f"p_{t}ns_MPa":p for t,p in field.items()})
                print(h,normalizing,name,"y source",entry[name]["source"]["projected_smoothed_centroid_y_over_R"],
                      "p90",result["90"]["central_p_MPa"],flush=True)
        out["cases"][f"h{h:g}um_dt{dt:g}ns"]={"optical_rays":rays,"optical_ds_um":ds,
                                                  "optical_dt_ns":optdt,"results":entry}
    (HERE/"acoustic_response_control.json").write_text(json.dumps(out,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
