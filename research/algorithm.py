from pathlib import Path
import numpy as np
from geometry import dims,geom_simple
from scipy.signal import find_peaks
M=['Hold','Linear','AR10','two_sided_AR','pattern']
BASE=['L','rough','jump','trend','right_rough','boundary_disagreement','ar_disagreement','pattern_distance']
FRAC=['H','HFD','slope4','slope6','D','msat','sat','haar','inter']
def ar(h,L):
    v=np.lib.stride_tricks.sliding_window_view(h,11)
    c=np.linalg.lstsq(np.c_[np.ones(len(v)),v[:,:10]],v[:,10],rcond=None)[0];a=list(h[-10:])
    for _ in range(L):a.append(c[0]+c[1:]@a[-10:])
    return np.array(a[10:])
def fractal(h):
    x=(h-h.mean())/max(h.std(),1e-12);k=[1,2,4,8];ener=[];ratio=[]
    for b in k:
        v=x.reshape(-1,2*b);ener.append(np.mean((v[:,:b].mean(1)-v[:,b:].mean(1))**2))
        d=x[b:]-x[:-b];ratio.append(np.mean(abs(d))/max(np.sqrt(np.mean(d*d)),1e-12))
    return dict(haar=np.log((ener[-1]+1e-10)/(ener[0]+1e-10)),inter=np.polyfit(np.log(k),np.log(np.maximum(ratio,1e-12)),1)[0],**geom_simple(x),**dims(x))
def analyze(left,right,L,with_frac=True):
    # All inputs disjoint from the missing block; histories are passed separately.
    h=left[-256:];r=right[:256];sd=max(h.std(),1e-12);t=np.arange(1,L+1)/(L+1)
    fw=ar(h,L+1);bw=ar(r[::-1],L)[::-1];line=(1-t)*h[-1]+t*r[0]
    w=8;v=np.lib.stride_tricks.sliding_window_view(h,L+2*w)
    dist=np.mean((v[:,:w]-h[-w:])**2+(v[:,-w:]-r[:w])**2,axis=1)
    idx=np.argsort(dist)[:3];adj=v[idx,w:w+L]+(h[-1]-v[idx,w-1])[:,None]*(1-t)+(r[0]-v[idx,w+L])[:,None]*t
    pred=np.stack([np.repeat(h[-1],L),line,fw[:-1],(1-t)*fw[:-1]+t*bw,adj.mean(0)])
    z=dict(L=L,rough=np.abs(np.diff(h)).mean()/sd,jump=abs(h[-1]-r[0])/sd,trend=np.polyfit(np.arange(len(h)),h/sd,1)[0],right_rough=np.abs(np.diff(r)).mean()/sd,boundary_disagreement=abs(fw[-1]-r[0])/sd,ar_disagreement=np.abs(fw[:-1]-bw).mean()/sd,pattern_distance=np.sqrt(dist[idx].mean())/sd)
    if with_frac:z.update(fractal(h))
    return z,pred
def score(left,y,right,pred):
    L=len(y);sd=max(left[-256:].std(),1e-12);den=np.linalg.norm(np.diff(y))
    def peaks(z):
        p=find_peaks(np.r_[left[-32:],z,right[:32]],distance=6,prominence=sd)[0]-32
        return p[(p>=-2)&(p<L+2)]
    def mismatch(a,b):
        i=j=hits=0
        while i<len(a) and j<len(b):
            if abs(a[i]-b[j])<=2:hits+=1;i+=1;j+=1
            elif a[i]<b[j]:i+=1
            else:j+=1
        return len(a)+len(b)-2*hits
    true=peaks(y)
    return dict(d=np.linalg.norm(np.diff(pred-y,axis=1),axis=1)/den if den>1e-12 else np.full(len(pred),np.nan),e=np.sqrt(np.mean((pred-y)**2,axis=1))/sd,p=np.array([mismatch(true,peaks(z)) for z in pred]))
