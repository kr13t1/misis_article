"""All recovery inputs are observations outside [start,start+length)."""
from pathlib import Path
from functools import lru_cache
import ctypes,subprocess
import numpy as np
from numpy.ctypeslib import ndpointer
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
CODE=Path(__file__).resolve().parent
so=CODE/'gp_core.so'
@lru_cache(None)
def load_geometry():
    if not so.exists() or so.stat().st_mtime<(CODE/'geometry.cpp').stat().st_mtime:
        subprocess.run(['c++','-std=c++17','-O3','-fPIC','-shared',str(CODE/'geometry.cpp'),'-o',str(so)],check=True)
    geo=ctypes.CDLL(str(so)).geometry
    ip=ndpointer(np.int32,flags='C_CONTIGUOUS');dp=ndpointer(np.float64,flags='C_CONTIGUOUS')
    geo.argtypes=[dp,ctypes.c_int,ctypes.c_int,ip,ip,ctypes.c_int,dp]
    return geo
@lru_cache(None)
def pairs(n,lag,w):
    i,j=np.triu_indices(n-7*lag,k=w+1)
    rng=np.random.default_rng(42+n+lag+w)
    keep=rng.choice(len(i),min(len(i),4096),replace=False)
    return i[keep].astype('i'),j[keep].astype('i')
def dims(x,lag=2,w=16,strict=0):
    i,j=pairs(len(x),lag,w);r=np.empty(20)
    load_geometry()(np.ascontiguousarray(x,dtype=float),len(x),lag,i,j,len(i),r)
    ix=7*strict
    return dict(slope4=r[ix+1],slope6=r[ix+2],sat=r[ix+3],msat=r[ix+4],D=r[ix+5],rec1=r[14],rec2=r[15],rec3=r[16],rec_cond=r[17])
def geom_simple(x):
    k=np.array([1,2,4,8,16])
    inc=np.array([np.sqrt(np.mean((x[b:]-x[:-b])**2)) for b in k])
    h=np.polyfit(np.log(k),np.log(inc),1)[0] if inc.min()>1e-10 else np.nan
    kg=np.arange(1,9)
    length=[(len(x)-1)/b**2*np.mean([abs(x[b:]-x[:-b])[m::b].mean() for m in range(b)]) for b in kg]
    hfd=np.polyfit(-np.log(kg),np.log(length),1)[0] if min(length)>1e-10 else np.nan
    return dict(H=h,HFD=hfd)
