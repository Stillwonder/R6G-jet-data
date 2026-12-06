"""Independent cylindrical-ray and linear absorption control for V29 geometry.

This is geometric optics with unsaturated one-photon attenuation. It does not
model R6G population kinetics, ray-wave diffraction, multiple reflections,
fluorescence heat conversion, or the experimentally unmeasured beam profile.
"""
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq
from scipy.special import gammainc

HERE = Path(__file__).resolve().parent
N_ETOH = 1.36
R = 193e-6/2
W = 1e-3
NA = 6.02214076e23
SIGMA0 = 45.8e-21
CONCENTRATIONS = (1e-5,1e-4,1e-3)


def ray(u, n):
    """Dimensionless inlet point, direction, internal path length, and T_in."""
    u = np.asarray(u)
    ci = np.sqrt(1-u*u)
    cr = np.sqrt(1-(u/n)**2)
    theta = np.arcsin(u)-np.arcsin(u/n)
    st, ct = np.sin(theta), np.cos(theta)
    length = 2*(u*st+ci*ct)
    rs = ((ci-n*cr)/(ci+n*cr))**2
    rp = ((n*ci-cr)/(n*ci+cr))**2
    transmission = 1-(rs+rp)/2
    return u,-ci,-st,ct,length,transmission


def caustic(u,n):
    """Envelope of refracted line rays, normalized to R."""
    x0,y0,dx,dy,length,_ = ray(u,n)
    theta_prime=1/np.sqrt(1-u*u)-1/(n*np.sqrt(1-(u/n)**2))
    distance = (dy+(u/y0)*dx)/theta_prime  # dy + u/s * sin(theta)
    return distance,length,x0+distance*dx,y0+distance*dy


def integrated_distribution(n, concentration, quadrature, fresnel):
    nodes, weights = leggauss(quadrature)
    x0,y0,dx,dy,length,transmission=ray(nodes,n)
    if not fresnel:
        transmission = np.ones_like(transmission)
    incident=np.exp(-2*(nodes*R/W)**2)
    alpha=1000*NA*SIGMA0*concentration
    optical_depth=alpha*R*length
    weighted=weights*incident*transmission
    f0=-np.expm1(-optical_depth)
    moment1=gammainc(2,optical_depth)/(alpha*R)
    moment2=2*gammainc(3,optical_depth)/(alpha*R)**2
    absorbed=float(np.dot(weighted,f0))
    incident_total=float(np.dot(weights,incident))
    y_moment=np.dot(weighted,y0*f0+dy*moment1)
    x2_moment=np.dot(weighted,x0*x0*f0+2*x0*dx*moment1+dx*dx*moment2)
    y_parts={}
    for height in (0.0,0.5,0.8):
        start=np.clip((height-y0)/dy,0,length)
        retained=np.exp(-alpha*R*start)-np.exp(-optical_depth)
        y_parts[f"y_greater_{height}R"] = float(np.dot(weighted,retained)/absorbed)
    result={"absorbed_fraction_of_incident_strip":absorbed/incident_total,
            "absorbed_optical_y_centroid_over_R":float(y_moment/absorbed),
            "absorbed_optical_x_rms_over_R":float(np.sqrt(x2_moment/absorbed)),
            "optical_depth_on_diameter_unsaturated":float(2*alpha*R),
            "far_side_fractions":y_parts}
    if n>1:
        uc=brentq(lambda uu:caustic(uu,n)[0]-caustic(uu,n)[1],.7,.99,xtol=1e-14)
        cap_nodes,cap_weights=leggauss(quadrature//2)
        cap_nodes=(cap_nodes+1)*(1-uc)/2+uc
        cap_weights=cap_weights*(1-uc)/2
        _,_,_,_,cap_length,cap_trans=ray(cap_nodes,n)
        if not fresnel:
            cap_trans=np.ones_like(cap_trans)
        cap_inc=np.exp(-2*(cap_nodes*R/W)**2)
        # Positive and negative impact parameters contribute equally.
        cap_incident=2*np.dot(cap_weights,cap_inc*cap_trans)
        cap_absorbed=2*np.dot(cap_weights,cap_inc*cap_trans*(-np.expm1(-alpha*R*cap_length)))
        result["caustic_capable_ray_incident_fraction"]=float(cap_incident/incident_total)
        result["caustic_capable_ray_absorbed_fraction"]=float(cap_absorbed/absorbed)
    return result


def main():
    uc=brentq(lambda uu:caustic(uu,N_ETOH)[0]-caustic(uu,N_ETOH)[1],.7,.99,xtol=1e-14)
    t_exit,t_len,xc,yc=caustic(uc,N_ETOH)
    assert abs(t_exit-t_len)<1e-11
    assert abs(xc*xc+yc*yc-1)<1e-10
    # Independent finite-difference envelope determinant at a noncritical ray.
    u=.91
    t, length,x,y=caustic(u,N_ETOH)
    h=1e-5
    def point(v):
        x0,y0,dx,dy,_,_=ray(v,N_ETOH)
        return np.array([x0+t*dx,y0+t*dy])
    derivative=(point(u+h)-point(u-h))/(2*h)
    _,_,dx,dy,_,_=ray(u,N_ETOH)
    determinant=derivative[0]*dy-derivative[1]*dx
    assert abs(determinant)<1e-8

    output={"assumptions":"parallel rays; air n=1, ethanol n=1.36; cylindrical interface; one entrance Fresnel factor; no saturation, multiple reflections or diffraction",
            "radius_um":R*1e6,"beam_gaussian_1e2_radius_mm":W*1e3,
            "caustic_first_inside_at_abs_impact_over_R":uc,
            "caustic_first_inside_xy_over_R":[float(xc),float(yc)],
            "caustic_tangent_numeric_determinant_at_u0p91":float(determinant),
            "samples":{}}
    for c in CONCENTRATIONS:
        key=f"{c:.0e}"
        output["samples"][key]={}
        for n,name,fresnel in ((1.0,"straight",False),(N_ETOH,"refracted",True),
                               (N_ETOH,"refracted_without_fresnel",False)):
            output["samples"][key][name]=integrated_distribution(n,c,768,fresnel)
        output["samples"][key]["quadrature_check_refracted_384"] = integrated_distribution(N_ETOH,c,384,True)
        output["samples"][key]["quadrature_check_refracted_1536"] = integrated_distribution(N_ETOH,c,1536,True)
    (HERE/"ray_geometry.json").write_text(json.dumps(output,indent=2),encoding="utf-8")
    print(json.dumps(output,indent=2))


if __name__=="__main__":
    main()
