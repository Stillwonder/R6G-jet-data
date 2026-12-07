"""Postprocess deposited heat; test beam width and energy scalings explicitly."""
import json
import sys
from pathlib import Path

if __name__ == '__main__' and (Path(__file__).resolve().parent/'archive/index.json').exists():
    raise SystemExit('Use python model/run.py --output-dir NEW_FOLDER --driver thermal_source to restore data and run this driver.')

import numpy as np
from scipy.optimize import brentq

HERE=Path(__file__).resolve().parent
MODEL=HERE
sys.path.insert(0,str(MODEL/"core"))
import nonlinear_ray_control as optics
from acoustic_response_control import project_heat

R=96.5e-6;RHOCP=789*2440


def calc(c,energy=15.,width=1.):
    tag=f"v34_heat_c{c:.5g}_E{energy:g}_w{width:g}"
    target=MODEL/"results"/f"{tag}.npz"
    if target.exists():return json.loads(target.with_suffix(".json").read_text())
    optics.W=width*1e-3
    optics.I_PK=2*energy*1e-3/(np.pi*optics.W**2*6e-9)
    x,q,m=project_heat(c,1.36,.5,2.,192,1.,.15,smoothing_um=2.4)
    xx,yy=np.meshgrid(x,x,indexing="ij");mask=xx*xx+yy*yy<R*R
    T=q/RHOCP
    result={**m,"c":c,"E_mJ":energy,"width_mm":width,"T0_K":293.15,
            "mean_temperature_rise_K":m["input_J_per_m"]/(np.pi*R*R*RHOCP),
            "peak_temperature_rise_K":float(T[mask].max()),"p99_temperature_rise_K":float(np.quantile(T[mask],.99)),
            "downstream_heat_fraction":float(q[yy>0].sum()/q.sum()),
            "intercept_fraction":float(__import__('math').erf(np.sqrt(2)*R/optics.W)),
            "source_construction":"same refracted singlet model; constant rho,cp; ray floor 0.5; smoothing sigma 2.4um"}
    np.savez_compressed(target,x_um=x*1e6,q_J_m3=q)
    target.with_suffix(".json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(tag,"mean/max/P99",result["mean_temperature_rise_K"],result["peak_temperature_rise_K"],result["p99_temperature_rise_K"],flush=True)
    return result


def main():
    concentrations=[1e-5,10**-4.5,1e-4,10**-3.5,1e-3]
    reference=[calc(c) for c in concentrations]
    width=[calc(1e-4,15.,w) for w in (1.18,1.24)]
    scans=[calc(c,e) for c in (1e-4,1e-3) for e in (31.5,56,84,168)]
    # 463.15 K is a stipulated high-temperature reference, not an established
    # ethanol spinodal for the unknown transient pressure/composition history.
    thresholds=[]
    for m in reference:
        entry={"c":m["c"],"model_scope":"constant-property extrapolation at fixed source shape"}
        for key,value in (("boiling",58.4),("highT_reference",170.)):
            entry[f"E_{key}_peak_mJ"]=15*value/m["peak_temperature_rise_K"]
            entry[f"E_{key}_p99_mJ"]=15*value/m["p99_temperature_rise_K"]
        thresholds.append(entry)
    report={"RHOCP_J_m3_K":RHOCP,"reference":reference,"width_tests":width,"energy_scans":scans,
            "conditional_temperature_references":thresholds,
            "highT_reference_is_not_spinodal_prediction":True,
            "c1e-2_excluded":"monomer constants and layer resolution are not justified; no extrapolated curve across that survey row"}
    (MODEL/"results/v34_thermal.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":main()
