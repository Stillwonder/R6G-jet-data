"""Recompute refracted sources and 50 ns 3D pressure for sigma_S +/-30%.

The same fractional variation changes excited-state attenuation and its heat-
yield coefficient K_Q consistently. No cuvette fitting, nuclei, or moving
interfaces are introduced. Baseline calculations are checked against V39 arrays.
"""
import csv
import json
import sys
import time
from pathlib import Path

if __name__ == '__main__' and (Path(__file__).resolve().parent/'archive/index.json').exists():
    raise SystemExit('Use python model/run.py --output-dir NEW_FOLDER --driver sigma_sensitivity_v40 to restore data and run this driver.')

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"core"))
import nonlinear_ray_control as optics
from acoustic_response_control import project_heat
from three_dimensional_source_control import acoustic, GAMMA, R

RESULTS=HERE/"results/v40_sigma"
RESULTS.mkdir(parents=True,exist_ok=True)
SIGMA_S_REFERENCE=25.5e-21


def run(c,multiplier,dt_ns=.25):
    tag=f"c{c:.0e}_sigma{multiplier:g}_dt{dt_ns:g}"
    path=RESULTS/(tag+".json")
    if path.exists():
        return json.loads(path.read_text())
    started=time.perf_counter()
    optics.SIGMA_S=SIGMA_S_REFERENCE*multiplier
    optics.K_Q=optics.TAU*optics.SIGMA_S/optics.E_PH
    coord,q,source=project_heat(c,1.36,.5,2.,192,1.,.15,smoothing_um=2.4)
    h,dz,dt=2e-6,4e-6,dt_ns*1e-9
    z=(np.arange(121)-60)*dz
    q3=np.asarray(q[:,:,None]*np.exp(-2*(z[None,None,:]/1e-3)**2),np.float32)
    times,center,fields=acoustic(q3,h,dz,dt,limit_ns=50)
    pressure=fields["50"]
    xx,yy=np.meshgrid(coord,coord,indexing="ij")
    inner=xx*xx+yy*yy<(.85*R)**2
    tensile=np.maximum(-pressure,0)*inner
    F=float(tensile[yy>0].sum()/tensile.sum())
    result={"c_mol_L":c,"sigma_multiplier":multiplier,"sigma_S_m2":optics.SIGMA_S,
        "K_Q_m2_s_J":optics.K_Q,"alpha_infty_over_alpha0":optics.SIGMA_S/(optics.SIGMA0+optics.SIGMA_EM),
        "heat_J_m":source["input_J_per_m"],"heat_centroid_y_over_R":source["projected_smoothed_centroid_y_over_R"],
        "Fplus50":F,"projection_energy_relative_residual":source["projection_energy_relative_residual"],
        "pstar_MPa":GAMMA*source["input_J_per_m"]/(np.pi*R*R)/1e6,
        "transmitted_heat_fraction":float(q[yy>0].sum()/q.sum()),
        "grid_um":[2,2,4],"dt_ns":dt_ns,"grid_shape":list(q3.shape),"pulse_ns":6,"energy_mJ":15,
        "smoothing_um":2.4,"ray_width_floor":.5,"rays":192,"ray_step_um":1,"optical_dt_ns":.15,
        "modeled_stage":"fixed-source single-phase 3D thermoacoustics to 50 ns","elapsed_s":time.perf_counter()-started}
    if multiplier==1 and dt_ns==.25:
        old=HERE/"results"/f"c{c:.0e}_h2_dz4_dt0.25_s2.4_j0.5.npz"
        with np.load(old) as data:
            q_error=float(np.linalg.norm(q-data["q_J_m3"])/np.linalg.norm(data["q_J_m3"]))
            p_error=float(np.linalg.norm((pressure-data["p50_MPa"])[inner])/np.linalg.norm(data["p50_MPa"][inner]))
        assert q_error<1e-11 and p_error<1e-5,(q_error,p_error)
        result["relative_source_error_to_archived_baseline"]=q_error
        result["relative_pressure_error_to_archived_baseline"]=p_error
    np.savez_compressed(RESULTS/(tag+".npz"),coord_um=coord*1e6,q_J_m3=q,p50_MPa=pressure,
                        time_ns=times,center_MPa=center)
    path.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result),flush=True)
    return result


def main():
    rows=[run(c,multiplier) for c in (1e-5,1e-4,1e-3) for multiplier in (1.,.7,1.3)]
    # The high-absorption source has the largest prior F+ sensitivity. Check
    # both varied endpoints at a halved time step on the unchanged grid.
    fine=[run(1e-3,multiplier,.125) for multiplier in (.7,1.3)]
    groups=[]
    for c in (1e-5,1e-4,1e-3):
        group=[r for r in rows if r["c_mol_L"]==c]
        groups.append({"c_mol_L":c,"Fplus50_min":min(r["Fplus50"] for r in group),
            "Fplus50_max":max(r["Fplus50"] for r in group),
            "heat_centroid_min":min(r["heat_centroid_y_over_R"] for r in group),
            "heat_centroid_max":max(r["heat_centroid_y_over_R"] for r in group)})
    time_checks=[]
    for check in fine:
        baseline=next(r for r in rows if r["c_mol_L"]==check["c_mol_L"] and r["sigma_multiplier"]==check["sigma_multiplier"])
        time_checks.append({"sigma_multiplier":check["sigma_multiplier"],
            "Fplus50_at_dt025":baseline["Fplus50"],"Fplus50_at_dt0125":check["Fplus50"],
            "absolute_change":abs(baseline["Fplus50"]-check["Fplus50"])})
    report={"parameter_scope":"sigma_S varied by +/-30% around literature input; sigma0 and sigma_em fixed",
        "both_SIGMA_S_and_K_Q_updated":True,"fitted_to_cuvette":False,"rows":rows,"groups":groups,
        "halved_time_step_checks":time_checks,"statistical_confidence_interval":False}
    (HERE/"results/v40_sigma_summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    fields=["c_mol_L","sigma_multiplier","sigma_S_m2","alpha_infty_over_alpha0","heat_J_m","heat_centroid_y_over_R","Fplus50","pstar_MPa"]
    with (HERE/"results/v40_sigma_summary.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fields,extrasaction="ignore");writer.writeheader();writer.writerows(rows)
    print(json.dumps({"groups":groups,"time_checks":time_checks},indent=2),flush=True)


if __name__=="__main__":main()
