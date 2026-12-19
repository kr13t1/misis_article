"""Positive control for the link between local scaling and conditional reconstruction."""
import numpy as np,pandas as pd
from scipy.linalg import toeplitz,cholesky,solve
from pathlib import Path
P=Path(__file__).parent
grid=np.array([.2,.5,.8])
def cov(H,n):
    k=np.arange(n,dtype=float);return toeplitz((abs(k+1)**(2*H)-2*k**(2*H)+abs(k-1)**(2*H))/2)
def weight(H,L,b=16):
    n=2*b+L+1;C=cov(H,n);A=np.zeros((2*b+1,n))
    A[:b,:b]=np.eye(b);A[b,b:b+L+1]=1;A[b+1:,b+L+1:]=np.eye(b)
    S=np.zeros((L,n));S[:,b:b+L]=np.tril(np.ones((L,L)))
    return solve(A@C@A.T,A@C@S.T,assume_a='pos').T
def run():
    rng=np.random.default_rng(349);rows=[]
    for H in grid:
        # Each replicate is a new independent Gaussian path, one occurrence per length.
        v=np.c_[np.zeros(500),rng.standard_normal((500,320))@cholesky(cov(H,320))]
        y=v.cumsum(1);left=y[:,:256]
        lag=np.array([1,2,4,8,16])
        fluct=np.array([np.sqrt(((left[:,k:]-left[:,:-k])**2).mean(1)) for k in lag])
        est=np.polyfit(np.log(lag),np.log(fluct),1)[0];idx=abs(est[:,None]-grid).argmin(1)
        for L in [4,16,32]:
            d=np.column_stack([v[:,240:256],y[:,256+L]-y[:,255],v[:,257+L:273+L]])
            true=y[:,256:256+L]-y[:,255,None]
            predictions=np.stack([d@weight(h,L).T for h in grid],axis=1)
            assert np.allclose(predictions[:,1],d[:,16,None]*np.arange(1,L+1)/(L+1))
            mse=((predictions-true[:,None,:])**2).mean(2)
            for i in range(len(idx)):rows.append((H,i,L,est[i],grid[idx[i]],*mse[i],mse[i,idx[i]],mse[i,np.where(grid==H)[0][0]]))
    d=pd.DataFrame(rows,columns=['H','rep','L','estimate','selected','fixed02','linear','fixed08','adaptive','oracle'])
    d.to_csv(P/'bridges.csv.gz',index=False)
    print(d.query('L==16').groupby('H')[['estimate','linear','adaptive','oracle']].mean())
if __name__=='__main__':run()
