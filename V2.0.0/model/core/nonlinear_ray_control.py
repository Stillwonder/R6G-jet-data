"""V29-like singlet kinetics along straight/refracted rays, exploratory only.

Lagrangian ray tubes conserve entrance power. Transverse focusing is modeled
through a ray Jacobian with an explicitly uncertain floor; no claim that a
particular regularization reproduces physical diffraction near a caustic.
Writes only inside this independent research directory.
"""
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

from ray_geometry import R, W, NA, SIGMA0, N_ETOH, ray

HERE = Path(__file__).resolve().parent
E_PH = 6.62607015e-34*299792458/532e-9
SIGMA_S = 25.5e-21
SIGMA_EM = 12e-21
TAU = 5.5e-9
PHI0 = .95
K_Q = TAU*SIGMA_S/E_PH
I_PK = 2*15e-3/(np.pi*W*W*6e-9)
PULSE = 6e-9


def one_ray(u, c, n, rays_weight, ds, dt, floor, return_time=False):
    x0,y0,dx,dy,length,trans=ray(u,n)
    l=R*length
    segments=max(1,int(np.ceil(l/ds)))
    dl=l/segments
    arc=(np.arange(segments)+.5)*dl/R
    xx=x0+arc*dx
    yy=y0+arc*dy
    if n==1:
        j=np.ones_like(arc)
    else:
        theta=np.arcsin(u)-np.arcsin(u/n)
        theta_prime=1/np.sqrt(1-u*u)-1/(n*np.sqrt(1-(u/n)**2))
        j=np.abs(np.cos(theta)+u/np.sqrt(1-u*u)*np.sin(theta)-arc*theta_prime)
        j=np.maximum(j,floor)
    initial_power=I_PK*np.exp(-2*(u*R/W)**2)*float(trans)*rays_weight*R
    ray_width=rays_weight*R
    N0=np.ones(segments)
    heat=np.zeros(segments)
    optical_loss=np.zeros(segments)
    count=round(PULSE/dt)
    assert abs(count*dt-PULSE)<1e-15
    heat_time=np.zeros((count,segments)) if return_time else None
    nd=1000*NA*c
    for step in range(count):
        stream=initial_power
        for k in range(segments):
            pop=N0[k]
            alpha=nd*(SIGMA0*pop+(SIGMA_S-SIGMA_EM)*(1-pop))
            midI=stream/(ray_width*j[k])*np.exp(-alpha*dl/2)
            for __ in range(3):
                rate_em=SIGMA_EM*midI/E_PH
                rate_total=(SIGMA0+SIGMA_EM)*midI/E_PH+1/TAU
                neq=(rate_em+1/TAU)/rate_total
                navg=neq+(pop-neq)*(-np.expm1(-rate_total*dt))/(rate_total*dt)
                alpha=nd*(SIGMA0*navg+(SIGMA_S-SIGMA_EM)*(1-navg))
                midI=stream/(ray_width*j[k])*np.exp(-alpha*dl/2)
            rate_em=SIGMA_EM*midI/E_PH
            rate_total=(SIGMA0+SIGMA_EM)*midI/E_PH+1/TAU
            neq=(rate_em+1/TAU)/rate_total
            transmitted=stream*np.exp(-alpha*dl)
            loss=(stream-transmitted)*dt
            optical_loss[k]+=loss
            heat_increment=loss*(1-PHI0/(1+K_Q*midI))
            heat[k]+=heat_increment
            if return_time:
                heat_time[step,k]=heat_increment
            N0[k]=neq+(pop-neq)*np.exp(-rate_total*dt)
            stream=transmitted
    result=(initial_power*PULSE, heat, optical_loss, xx, yy, j.min())
    return (*result,heat_time) if return_time else result


def calculate(c,n,quadrature,ds,dt,floor):
    nodes,weights=leggauss(quadrature)
    incident_strip=np.dot(weights,np.exp(-2*(nodes*R/W)**2))*R*I_PK*PULSE
    heat_total=0.
    absorption_total=0.
    incident_after_fresnel=0.
    y_heat=0.
    x2_heat=0.
    back=0.
    back08=0.
    min_j=1e6
    for u,w in zip(nodes,weights):
        incident,heat,loss,xx,yy,j_min=one_ray(u,c,n,w,ds,dt,floor)
        incident_after_fresnel+=incident
        heat_total+=float(heat.sum())
        absorption_total+=float(loss.sum())
        y_heat+=float(np.dot(heat,yy))
        x2_heat+=float(np.dot(heat,xx*xx))
        back+=float(heat[yy>0].sum())
        back08+=float(heat[yy>.8].sum())
        min_j=min(min_j,j_min)
    assert absorption_total <= incident_after_fresnel*(1+1e-10)
    assert heat_total <= absorption_total*(1+1e-10)
    return {"E_in_strip_J_m":incident_strip,"E_after_entrance_J_m":incident_after_fresnel,
            "E_abs_J_m":absorption_total,"E_heat_J_m":heat_total,
            "heat_y_centroid_over_R":y_heat/heat_total,
            "heat_x_rms_over_R":float(np.sqrt(x2_heat/heat_total)),
            "heat_fraction_y_greater_0":back/heat_total,
            "heat_fraction_y_greater_0p8R":back08/heat_total,
            "min_effective_j":min_j}


def main():
    # The ray Jacobian floor is a model sensitivity, not a measured beam waist.
    settings=((96,2e-6,.3e-9),(192,1e-6,.15e-9))
    out={"model":"V29-like two-population kinetics with a refracted ray-tube intensity Jacobian and ad hoc caustic cutoff",
         "parameters":{"n":N_ETOH,"R_um":R*1e6,"incident_total_pulse_mJ":15,
                       "pulse_ns":6,"gaussian_w_mm":W*1e3,
                       "K_Q":K_Q,"sigma0_m2":SIGMA0},"runs":{}}
    for c in (1e-5,1e-4,1e-3):
        key=f"{c:.0e}"
        out["runs"][key]={}
        for q,ds,dt in settings:
            setup=f"q{q}_ds{ds*1e6:g}_dt{dt*1e9:g}"
            out["runs"][key][setup]={}
            for n,name,floor in ((1.,"straight",1.),(N_ETOH,"refracted_floor_0p25",.25),
                                 (N_ETOH,"refracted_floor_0p5",.5),
                                 (N_ETOH,"refracted_floor_1",1.)):
                result=calculate(c,n,q,ds,dt,floor)
                out["runs"][key][setup][name]=result
                print(key,setup,name,"Eheat J/m",round(result["E_heat_J_m"],6),
                      "y/R",round(result["heat_y_centroid_over_R"],5),flush=True)
    (HERE/"nonlinear_ray_control.json").write_text(json.dumps(out,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
