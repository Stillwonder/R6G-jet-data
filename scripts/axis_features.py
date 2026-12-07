"""Image-only axis fit and survey features. Call with the original survey directory."""
from pathlib import Path
import csv,hashlib,json,sys
import numpy as np
from PIL import Image,ImageFilter,ImageDraw
from scipy.signal import find_peaks
from scipy.ndimage import label

M=Path(__file__).resolve().parent
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
def axis(a,seed):
    # Locate the two refracting edge bands separately in thin axial strips.
    pts=[]
    for y in range(30,len(a)-24,40):
        v=a[y-12:y+13].mean(0); p,pr=find_peaks(-v,prominence=13,distance=3)
        good=np.flatnonzero(abs(p-seed)<73);pairs=[]
        for i in good:
            for j in good:
                gap=p[j]-p[i];mid=(p[i]+p[j])/2
                if 21<=gap<=35 and abs(mid-seed)<=46:
                    score=min(pr['prominences'][i],pr['prominences'][j])-1.4*abs(gap-27)-.3*abs(mid-seed);pairs.append((score,mid,gap))
        if pairs:pts.append((y,*max(pairs)[1:]))
    if len(pts)<5:raise ValueError(('edge support',len(pts)))
    y,x,g=np.array(pts).T
    # Largest straight-line consensus. Constrain slopes using the nearly vertical field of view.
    slopes=np.linspace(-.035,.035,71);ints=np.median(x[None,:]-slopes[:,None]*y,axis=1);res=abs(x[None,:]-slopes[:,None]*y-ints[:,None]);k=np.argmin(np.median(res,axis=1));ok=res[k]<3
    for _ in range(3):
        slope,inter=np.polyfit(y[ok],x[ok],1);ok=abs(x-inter-slope*y)<2.5
    if ok.sum()<5:raise ValueError('insufficient straight segment')
    return inter,slope,ok.sum(),np.median(abs(x[ok]-inter-slope*y[ok])),np.ptp(y[ok]),pts
def features(a,axisx,delta=0,overlay=False):
    h=len(a);yy=np.arange(h);cx=np.rint(axisx).astype(int)+delta; grid=cx[:,None]+np.arange(-180,180);roi=a[yy[:,None],grid.clip(0,a.shape[1]-1)]
    cont=np.asarray(Image.fromarray(roi).filter(ImageFilter.GaussianBlur(18)),dtype=np.int16)-roi;dark=cont>np.clip(np.percentile(cont,97),30,65);dark&=(grid>=0)&(grid<a.shape[1]);c=180
    y0,x0=np.nonzero(dark&~np.pad(dark[:,:-1],((0,0),(1,0))));y1,x1=np.nonzero(dark&~np.pad(dark[:,1:],((0,0),(0,1))));assert np.array_equal(y0,y1)
    dist=np.maximum.reduce([x0-c,c-x1,np.zeros_like(x0)]);o=np.lexsort((x0,dist,y0));s=o[np.r_[True,np.diff(y0[o])!=0]] if len(o) else o;s=s[dist[s]<=68];valid=np.zeros(h,bool);valid[y0[s]]=1
    left=np.maximum(0,c-x0[s]).max(initial=0);right=np.maximum(0,x1[s]-c).max(initial=0);mask=dark&valid[:,None];mask[:,c-29:c+30]=False;al=mask[:,:c].sum();ar=mask[:,c+1:].sum();area=al+ar
    active=mask.sum(1)>=8.5; starts=np.flatnonzero(np.diff(np.r_[False,active,False].astype(int))==1);ends=np.flatnonzero(np.diff(np.r_[False,active,False].astype(int))==-1);cc,n=label(mask[::4,::4]); nc=(np.bincount(cc.ravel(),minlength=n+1)[1:]>=2).sum()
    if overlay:return roi,mask,(int(y0[s][np.argmax(c-x0[s])]),int(left)),(int(y0[s][np.argmax(x1[s]-c)]),int(right))
    return dict(al=int(al),ar=int(ar),left=int(left),right=int(right),a=float(area/mask.size),ell=float(max(left,right)*5.64),ns=int(np.sum(ends-starts>=2)),nc=int(nc),Ba=(float(ar/area) if area else ''),Bl=(float(right/(left+right)) if area and left+right else ''))