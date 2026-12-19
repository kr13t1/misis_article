"""Recalculate published aggregates and post-hoc grid headroom from archived scores.
Run from anywhere: python recheck.py. No hidden target is used to tune a method.
"""
from pathlib import Path
import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent
METHODS = ['fixed02', 'linear', 'fixed08', 'adaptive', 'analog']
FIXED = METHODS[:3]
GRID = np.array([.2,.5,.8])


def summarize(path, reference, cohort):
    df = pd.read_csv(path)
    if 'cohort' not in df:
        df['cohort'] = cohort
    rows = []
    for group, t in df.groupby('cohort'):
        keys = ['subject', 'start']
        assert not t.duplicated(keys + ['method']).any()
        p = t.pivot(index=keys, columns='method', values='nrmse')
        assert set(p.columns) == set(METHODS)
        assert np.isfinite(p).all().all() and (p >= 0).all().all()
        a = t[t.method == 'adaptive'].set_index(keys).reindex(p.index)
        ind = np.abs(a.estimate.to_numpy()[:,None] - GRID).argmin(axis=1)
        np.testing.assert_array_equal(a.H.to_numpy(), GRID[ind])
        np.testing.assert_allclose(p.adaptive, p[FIXED].to_numpy()[np.arange(len(p)), ind], atol=1e-12, rtol=1e-12)
        mean = lambda x: x.groupby(level='subject').mean().mean()
        per = p.groupby(level='subject').mean()
        diff = per.adaptive-per.fixed02
        boot = np.random.default_rng(20261203).choice(diff.to_numpy(),(20000,len(diff))).mean(axis=1)
        best = per[FIXED].mean().idxmin()
        oracle = p[FIXED].min(axis=1)
        d = p.adaptive-p[best]
        headroom = mean(p[best]-oracle)
        regret = mean(p.adaptive-oracle)
        gain = mean(d.clip(upper=0))
        harm = mean(d.clip(lower=0))
        np.testing.assert_allclose(regret-headroom,mean(d),atol=1e-12)
        np.testing.assert_allclose(gain+harm,mean(d),atol=1e-12)
        row = dict(cohort=group,people=len(per),masks=len(p),**per.mean().to_dict(),
                   delta02=diff.mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),
                   best_fixed_posthoc=best,oracle=mean(oracle),headroom=headroom,regret=regret,
                   gain=gain,harm=harm,changed=int((a.H.to_numpy()!=GRID[FIXED.index(best)]).sum()),
                   improved=int((d<-1e-12).sum()),worsened=int((d>1e-12).sum()))
        rows.append(row)
    result=pd.DataFrame(rows)
    old=pd.read_csv(reference)
    if cohort=='UCI':
        old=old[old.reference=='fixed02'].assign(cohort='UCI')
    for row in result.itertuples():
        o=old[old.cohort==row.cohort].iloc[0]
        np.testing.assert_allclose([row.delta02,row.lo,row.hi],[o.delta,o.lo,o.hi],atol=1e-12)
    return result

if __name__=='__main__':
    d=pd.concat([summarize(P/'blocks.csv.gz',P/'contrasts.csv','force'),summarize(P/'chest_blocks.csv.gz',P/'chest_contrasts.csv','UCI')],ignore_index=True)
    d.to_csv(P/'recheck_summary.csv',index=False)
    print(d.to_string(index=False,float_format=lambda x:f'{x:.6f}'))
