"""Recompute aggregate and paired scores from target-day sums. Python 3 + NumPy."""
import os, json, csv
from pathlib import Path
for name in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[name]='1'
import numpy as np
root=Path(__file__).resolve().parent
def save(name,rows):
    with (root/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
def read(name):return json.loads((root/name).read_text())
conf=read('protocol.json')
keys='ABCD'
names=['projection','half']
labels=['Coast','Alluvial plain','Coastal cities','Lakes','Basin','Mountains','River valley','Plateau']
assert conf['regions']==['east/NorthEast','east/NorthWest','east/SouthEast','east/SouthWest','sw/NorthEast','sw/NorthWest','sw/SouthEast','sw/SouthWest']
x=np.load(root/'matched.npz')
n,ss,ae,sd,hist,ex,time=[x[k] for k in ('n','sse','sae','sd','history','excess','cost_ns')]
assert (n.sum(0)==np.array(conf['cells'])[:,None]*30*337).all()
assert n.sum()==6810904800 and np.isfinite(ss).all()
assert (np.isfinite(ex).sum((1,2,3,4))==27456).all()
assert np.nanmax(ex)<1e-9
weights=np.arange(366)
assert np.array_equal(n[:,0,0]//conf['cells'][0],np.minimum(30,np.minimum(weights+1,366-weights)))
rmse=np.sqrt(ss.sum(2)/n.sum(0))
mae=ae.sum(2)/n.sum(0)
nr=rmse/sd
score=nr.mean(axis=(-1,-2))
na=mae/sd
summary=[]; cells=[]; contrasts=[]; blocks=[]
for a,key in enumerate(keys):
    seal,end=hist[a].reshape(-1,2).mean(0)
    cost=time[a,1:].sum((-1,-2))/1e6
    cnt=np.isfinite(ex[a-2]).sum() if a>1 else 0
    summary.append(dict(arm=key,projection=score[0,a],half=score[1,a],projection_nMAE=na[0,a].mean(),half_nMAE=na[1,a].mean(),seal=seal,final=end,drift=end-seal,median_update_ms=np.median(cost),p95_update_ms=np.percentile(cost,95),max_update_ms=cost.max(),checks=cnt,above_cap=(ex[a-2]>0).sum() if cnt else '',above_tol=(ex[a-2]>1e-9).sum() if cnt else '',max_excess=max(0.,np.nanmax(ex[a-2])) if cnt else ''))
    for u in range(4):
        v,e=hist[a,u].mean((0,1))
        blocks.append(dict(arm=key,block=u+1,days=89 if u==0 else 90,seal=v,final=e,drift=e-v,relative_drift_pct=100*(e-v)/v))
    for j,label in enumerate(labels):
        for k,gas in enumerate(conf['channels']):
            for q,mode in enumerate(names):
                cells.append(dict(arm=key,readout=mode,window=label,pollutant=gas,n=int(n[:,j,k].sum()),sd=sd[j,k],RMSE=rmse[q,a,j,k],nRMSE=nr[q,a,j,k],MAE=mae[q,a,j,k],nMAE=na[q,a,j,k]))
for L in conf['blocks']:
    B=conf['nboot']
    rng=np.random.default_rng(2026+L)
    draws=(rng.integers(0,366,(B,(365+L)//L,1))+np.arange(L))%366
    count=np.stack([np.bincount(row,minlength=366) for row in draws.reshape(B,-1)[:,:366]]).astype('f8')
    denom=(count@n.reshape(366,-1)).reshape(B,8,6)
    reps=np.sqrt((count@ss.transpose(2,0,1,3,4).reshape(366,-1)).reshape(B,2,4,8,6)/denom[:,None,None,:,:])/sd
    means=reps.mean((-1,-2))
    for q,name in enumerate(names):
        for pair in conf['pairs']:
            i,j=map(keys.index,pair)
            diff=means[:,q,i]-means[:,q,j]
            lo,hi=np.quantile(diff,[.025,.975])
            contrasts.append(dict(readout=name,contrast=pair[0]+'-'+pair[1],block_days=L,delta=score[q,i]-score[q,j],lo=lo,hi=hi))
for name,rows in [('summary',summary),('cells',cells),('history',blocks),('paired',contrasts)]:save(name,rows)
print((root/'summary.csv').read_text());print((root/'paired.csv').read_text())
