"""Check retention, paired intervals, ranking variants and tile-local masking. NumPy only."""
import csv,os
from datetime import date,timedelta
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import numpy as np
p=Path(__file__).resolve().parent
d=np.load(p/'updates.npz',allow_pickle=False)
def risk(weights):
    k=weights.shape[1]
    w=weights.reshape(4,k,8,6,30,4)
    return np.einsum('abijhc,bijhcd,abijhd->abij',w,d['G'][:k],w)-2*(weights*d['cross'][:k]).sum(-1)+d['q'][None,:k]
sealed=risk(d['sealed'])
np.testing.assert_allclose(sealed,d['original'][...,0],rtol=1e-11)
for field,m in [('last_issue',3),('first_four_end',4)]:
    risk1=risk(np.broadcast_to(d[field][:,None],(4,m,8,6,120)))
    if m==4:np.testing.assert_allclose(risk1,d['original'][...,1],rtol=1e-11)
    x,y=sealed[:,:m].mean((1,2,3)),risk1.mean((1,2,3))
    print(field,'A to D mean sealed, endpoint, relative change (%)',x,y,100*(y/x-1))
    print('corresponding relative ceiling for D (%)',.1/x[3])
print('Head-days unchanged B-D',d['repeats'],'median ms A-D',np.median(d['cost_ms'],axis=1))
for e in d['excess']:print('valid checks and above 0, 1e-9, max',np.isfinite(e).sum(),(e>0).sum(),(e>1e-9).sum(),np.nanmax(e))
grid=d['grid']
base=date(2023,11,17)
count=np.bincount(grid[grid>=0]);masked=duplicate=0
for day,hits in enumerate(np.convolve(np.ones(337,dtype=int),np.ones(45,dtype=int))):
    rng=np.random.default_rng(np.random.SeedSequence([2026,(base+timedelta(days=day)).toordinal()]))
    i,j=rng.integers(0,105,size=2)
    affected=grid[:,i:i+24,j:j+24]
    v=affected[affected>=0]
    assert len(v)==len(np.unique(v))
    masked+=len(v)*hits
    duplicate+=(count[v]>1).sum()*hits
print('per channel, masked and available elsewhere, pct',masked,duplicate,100*duplicate/masked,100*masked/(337*45*112280))
with (p/'window_scores.csv').open(encoding='utf8',newline='') as f:rows=list(csv.DictReader(f))
methods=sorted(set(r['system'] for r in rows))
for cols in ('MSE RMSE MAE MAPE WAPE NMB R2 CORR IOA PSNR SSIM','WAPE NMB R2 CORR IOA PSNR SSIM'):
    ranks=[]
    for window in sorted(set(r['window'] for r in rows)):
        section={r['system']:r for r in rows if r['window']==window}
        for metric in cols.split():
            vals=np.array([float(section[m][metric]) for m in methods])
            if metric=='NMB':vals=abs(vals)
            if metric in ['CORR','IOA','R2','PSNR','SSIM']:vals=-vals
            ranks.append(1+(vals[:,None]<vals[None,:]-1e-12).sum(0))
    ranks=np.array(ranks);k=methods.index('ridge_dual')
    print('metrics',cols,'wins',int((ranks[:,k]==1).sum()),'top2',int((ranks[:,k]<=2).sum()),'mean rank',ranks[:,k].mean(),'overall',1+sum(ranks.mean(0)<ranks[:,k].mean()))
n=d['n'];sse=d['sse'];sd=d['sd']
raw=np.sqrt(sse.sum(2)/n.sum(0))/sd
print('point nRMSE',raw.mean((2,3)))
print('D-B projected, by window',raw[0,3].mean(1)-raw[0,1].mean(1))
dc=1000*(raw[0,3]-raw[0,2])
db=1000*(raw[0,3]-raw[0,1])
assert (dc.mean(1)<0).all() and (db.mean(1)<0).sum()==5
np.testing.assert_allclose([dc.mean(0)[2],db.mean(0)[3],db.mean(0)[5]],[0.442,3.642,1.019],rtol=0,atol=0.0005)
print('Projected D-C and D-B by species, x1000',dc.mean(0),db.mean(0))
# Nested diagnostic. The first 2,000 draws reproduce the original analysis.
for length in (30,60):
    rng=np.random.default_rng(2026+length)
    rep=[]
    for batch in range(50):
        idx=(rng.integers(0,366,(2000,(365+length)//length,1))+np.arange(length))%366
        counts=np.zeros((2000,366),dtype='f8')
        np.add.at(counts,(np.arange(2000)[:,None],idx.reshape(2000,-1)[:,:366]),1.)
        denom=(counts@n.reshape(366,-1)).reshape(2000,8,6)
        ss=(counts@sse.transpose(2,0,1,3,4).reshape(366,-1)).reshape(2000,2,4,8,6)
        rep.append((np.sqrt(ss/denom[:,None,None])/sd).mean((-1,-2)))
    samples=np.concatenate(rep)
    for code in ['BA','CB','DC','DB','DA']:
        i,j=['ABCD'.index(c) for c in code]
        delta=samples[:,:,i]-samples[:,:,j]
        for size in [2000,100000]:
            print(length,code,size,'95% CI, rows lower/upper and columns projection/half',np.quantile(delta[:size],[.025,.975],axis=0).ravel())

# One normalization check from projection A (the frozen prediction) to the four sealed blocks.
sd_fit=sd.astype(np.float32).astype(np.float64)
def reconstruct_q(scale):
    daily=sse[0,0]/n/(scale*scale)
    return np.stack([daily[max(0,i*90-1):i*90+89].mean(0) for i in range(4)])
q_ref=d['q']
np.testing.assert_allclose(reconstruct_q(sd_fit),q_ref,rtol=5e-14,atol=1e-15)
print('Max relative deviation for q using score and training scales',*[np.max(abs(reconstruct_q(k)/q_ref-1)) for k in (sd,sd_fit)])
# A non-circular sensitivity analysis for the same fixed issued trajectories.
for length in (30,60):
    rng=np.random.default_rng(2026+length)
    rep=[]
    for batch in range(50):
        idx=rng.integers(0,367-length,(2000,(365+length)//length,1))+np.arange(length)
        counts=np.zeros((2000,366),dtype='f8')
        np.add.at(counts,(np.arange(2000)[:,None],idx.reshape(2000,-1)[:,:366]),1.)
        denom=(counts@n.reshape(366,-1)).reshape(2000,8,6)
        ss=(counts@sse[0,1:4].transpose(1,0,2,3).reshape(366,-1)).reshape(2000,3,8,6)
        rep.append((np.sqrt(ss/denom[:,None])/sd).mean((-1,-2)))
    samples=np.concatenate(rep)
    for i in [0,1]:
        delta=samples[:,2]-samples[:,i]
        print('Moving blocks',length,['D-B','D-C'][i],np.quantile(delta,[.025,.975])*1000)
        bounds=np.quantile(delta,[.025,.975])*1000
        reference={(30,0):(-3.578,0.103),(30,1):(-5.103,-1.032),(60,0):(-3.283,0.087),(60,1):(-6.352,-1.042)}
        np.testing.assert_allclose(bounds,reference[length,i],rtol=0,atol=.0005)
