from evaluate import ROOT,predict,labels,L
import zipfile,sys,hashlib
import pandas as pd,numpy as np
from pathlib import Path
def run(path):
    rows=[];coverage=[]
    with zipfile.ZipFile(path) as z:
        for i in range(1,16):
            v=pd.read_csv(z.open(f'{i}.csv'),header=None,names=['id','x','y','z','label'])
            boundaries=v.label.ne(v.label.shift()) | v.id.diff().ne(1)
            for _,g in v[v.label==4].groupby(boundaries.cumsum()):
                x=g.x.to_numpy(float)
                starts=range(256,len(x)-L-256+1,544)
                kept=0
                for s in starts:
                    left=x[s-256:s];right=x[s+L:s+L+256]
                    if not np.isfinite(x[s-256:s+L+256]).all() or left.std()<=1e-10:continue
                    kept+=1
                    pred,h,h_used=predict(left,right)
                    y=x[s:s+L]
                    for label,p in zip(labels,pred):
                        r=np.sqrt(np.mean((p-y)**2))
                        rows.append([i,int(g.index[s]),label,h,h_used,r/left.std(),r,abs(p.max()-y.max())])
                coverage.append([i,g.index[0],len(g),len(starts),kept])
    df=pd.DataFrame(rows,columns='subject start method estimate H nrmse rmse_raw peak_raw'.split())
    df.to_csv(ROOT/'chest_blocks.csv.gz',index=False)
    pd.DataFrame(coverage,columns='subject start length candidates kept'.split()).to_csv(ROOT/'chest_coverage.csv',index=False)
    units=df.groupby(['subject','method'])[['nrmse','rmse_raw','peak_raw']].mean()
    units.to_csv(ROOT/'chest_subjects.csv')
    a=units.nrmse.unstack()
    summary=[]
    for base in ['fixed02','fixed08','linear','analog']:
        d=a.adaptive-a[base]
        bounds=np.quantile(np.random.default_rng(20261203).choice(d,(20000,len(d))).mean(1),[.025,.975])
        summary.append([base,len(d),d.mean(),*bounds,(d<0).sum(),(d>0).sum()])
    print(units.groupby('method').mean(),df.query("method=='adaptive'").H.value_counts())
    out=pd.DataFrame(summary,columns='reference n delta lo hi better worse'.split());out.to_csv(ROOT/'chest_contrasts.csv',index=False);print(out)
    (ROOT/'chest_sha256.txt').write_text(hashlib.sha256(Path(path).read_bytes()).hexdigest()+'  chest287.zip\n')
if __name__=='__main__':run(sys.argv[1])
