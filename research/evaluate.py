"""Reproduce the external cohort experiment in the directory containing this file."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from bridges import weight,grid
from algorithm import analyze

ROOT=Path(__file__).resolve().parent
L=16
weights=np.stack([weight(h,L) for h in grid])
labels=['fixed02','linear','fixed08','adaptive','analog']
def predict(left,right):
    lags=np.array([1,2,4,8,16])
    rms=np.array([np.sqrt(np.mean((left[k:]-left[:-k])**2)) for k in lags])
    h=np.polyfit(np.log(lags),np.log(rms),1)[0] if rms.min()>0 else .5
    i=abs(grid-h).argmin()
    obs=np.r_[np.diff(left[-17:]),right[0]-left[-1],np.diff(right[:17])]
    bridges=weights@obs+left[-1]
    _,pool=analyze(left,right,L,with_frac=False)
    np.testing.assert_allclose(bridges[1],pool[1],atol=1e-8)
    return np.vstack([bridges,bridges[i],pool[-1]]),h,grid[i]

def run():
    rows=[];coverage=[];manifest=[]
    for name in (ROOT/'files.txt').read_text().splitlines():
        path=ROOT/'data'/name
        t,x=np.loadtxt(path,usecols=[0,17],unpack=True)
        manifest.append([name,len(x),hashlib.sha256(path.read_bytes()).hexdigest()])
        for s in range(256,len(x)-L-256+1,544):
            start=s-256;end=s+L+256
            times=t[start:end]; signal=x[start:end]
            reason='used'
            if not np.isfinite(signal).all() or not np.isfinite(times).all():reason='nonfinite'
            elif np.max(abs(np.diff(times)-.01))>.002000001:reason='clock'
            elif x[start:s].std()<=1e-10:reason='constant'
            coverage.append([name,s,reason])
            if reason!='used':continue
            left=x[start:s];right=x[s+L:end]
            pred,h,h_used=predict(left,right)
            if s==256:
                masked=x.copy();masked[s:s+L]=np.nan
                np.testing.assert_equal(pred,predict(masked[start:s],masked[s+L:end])[0])
            truth=x[s:s+L]
            for label,p in zip(labels,pred):
                rmse=np.sqrt(np.mean((p-truth)**2))
                rows.append([name[:2],name[:6],s,label,h,h_used,rmse/left.std(),rmse,abs(p.max()-truth.max()),np.sum(p< -1e-9)])
    df=pd.DataFrame(rows,columns='cohort subject start method estimate H nrmse rmse_N peak_N negative_points'.split())
    df.to_csv(ROOT/'blocks.csv.gz',index=False)
    pd.DataFrame(manifest,columns=['filename','samples','sha256']).to_csv(ROOT/'manifest.csv',index=False)
    pd.DataFrame(coverage,columns=['filename','start','status']).to_csv(ROOT/'coverage.csv',index=False)
    units=df.groupby(['cohort','subject','method'])[['nrmse','rmse_N','peak_N']].mean().reset_index()
    units.to_csv(ROOT/'subjects.csv',index=False)
    print(units.groupby(['cohort','method'])[['nrmse','rmse_N','peak_N']].mean().round(4))
    contrasts=[]
    for group,tab in units.groupby('cohort'):
        a=tab.pivot(index='subject',columns='method',values='nrmse')
        diff=a.adaptive-a.fixed02
        boot=np.random.default_rng(20261203).choice(diff,(20000,len(diff))).mean(1)
        contrasts.append([group,len(diff),len(df.query("cohort==@group and method=='adaptive'")),diff.mean(),*np.quantile(boot,[.025,.975]),sum(diff<0),sum(diff>0)])
    summary=pd.DataFrame(contrasts,columns='cohort people masks delta lo hi better worse'.split())
    summary.to_csv(ROOT/'contrasts.csv',index=False)
    print(summary)
    print(df.query("method=='adaptive'").groupby(['cohort','H']).size())
if __name__=='__main__':run()
