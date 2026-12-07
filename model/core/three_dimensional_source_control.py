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

from acoustic_response_control import project_heat
from ray_geometry import N_ETOH, R

HERE = Path(__file__).resolve().parent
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
