from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.linalg import cholesky

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bridges import cov, grid, weight

def noise_weights(h, sigma, length=16, side=16):
    # Differences are taken across all observed levels including the gap.
    span = 2*side + length + 1
    observed = np.r_[np.arange(side+1),np.arange(side+length+1,span+1)]
    diffs = np.diff(np.eye(span+1)[observed],axis=0)
    cumulative = np.tri(span+1,span,k=-1)
    A = diffs @ cumulative
    target = cumulative[side+1:side+length+1] - cumulative[side]
    C = cov(h,span)
    cross = target @ C @ A.T - sigma**2 * diffs[:,side][None,:]
    var = A @ C @ A.T + sigma**2 * diffs @ diffs.T
    return np.linalg.solve(var,cross.T).T

def simulate():
    rng = np.random.default_rng(12637)
    n = 600
    weights = np.stack([weight(h,16) for h in grid])
    rows = []
    for initial in (.2,.8):
        for final in (.2,.8):
            inc = np.column_stack([rng.normal(size=(n,size)) @ cholesky(cov(h,size))
                                   for size,h in [(192,initial),(128,final)]])
            clean = np.column_stack([np.zeros(n), inc.cumsum(1)])
            noise = rng.normal(size=clean.shape)
            for sigma in (0,1):
                matched = noise_weights(final,sigma)
                if sigma==0:
                    np.testing.assert_allclose(matched,weight(final,16),atol=1e-10)
                obs = clean + sigma*noise
                left, right = obs[:,:257], obs[:,273:]
                target = clean[:,257:273]
                context = np.column_stack([np.diff(left[:,-17:]),right[:,0]-left[:,-1],
                                           np.diff(right[:,:17])])
                pred = np.einsum('mlk,nk->nml',weights,context)+left[:,-1,None,None]
                np.testing.assert_allclose(pred[:,1],left[:,-1,None]+(right[:,0]-left[:,-1])[:,None]*np.arange(1,17)/17,atol=1e-10)
                loss = ((pred-target[:,None,:])**2).mean(2)
                matched_loss = ((context @ matched.T + left[:,-1,None]-target)**2).mean(1)
                for length in (64,256):
                    hist = left[:,-length:]
                    lags = np.array([1,2,4,8,16])
                    rms = [np.sqrt(((hist[:,k:]-hist[:,:-k])**2).mean(1)) for k in lags]
                    h = np.polyfit(np.log(lags),np.log(rms),1)[0]
                    selected = abs(h[:,None]-grid).argmin(1)
                    adaptive = loss[np.arange(n),selected]
                    rows.append(pd.DataFrame(dict(initial=initial,final=final,sigma=sigma,window=length,rep=np.arange(n),correct=grid[selected]==final,estimate=h,matched_model=matched_loss,adaptive=adaptive,linear=loss[:,1],fixed02=loss[:,0],fixed08=loss[:,2],delta=adaptive-loss[:,1])))
    d=pd.concat(rows)
    d.to_csv(HERE/'stress_paths.csv.gz',index=False)
    summary=d.groupby(['initial','final','sigma','window']).agg(correct=('correct','mean'),mse=('adaptive','mean'),linear=('linear','mean'),delta=('delta','mean'),se=('delta','sem'),matched_model=('matched_model','mean'))
    summary.to_csv(HERE/'stress.csv')
    print(summary.round(3))

def switches():
    d=pd.read_csv(HERE.parent/'masks.csv.gz').query("pool==5 and L==16")
    key=['domain','group','s']
    x=d[d.rule=='full_shape'].merge(d[d.rule=='base_shape'],on=key,suffixes=('_full','_base'),validate='one_to_one')
    x['changed']=x.choice_full!=x.choice_base
    x['delta']=x.shape_full-x.shape_base
    assert (x.loc[~x.changed,'delta']==0).all() and len(x)==992
    x['helped']=x.delta < -1e-12
    x['hurt']=x.delta > 1e-12
    x['gain']=x.delta.clip(upper=0)
    x['harm']=x.delta.clip(lower=0)
    cols=['changed','helped','hurt','delta','gain','harm']
    summary=x.groupby(['domain','group'])[cols].mean().groupby('domain').mean()
    summary['switches']=x.groupby('domain').changed.sum()
    summary['positions']=x.groupby('domain').size()
    summary.to_csv(HERE/'switches.csv')
    print(summary.round(4))

if __name__=='__main__':
    simulate()
