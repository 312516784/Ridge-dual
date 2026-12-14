"""Standalone GPU replay. python reproduce.py INPUTS.npz NEW_DIRECTORY"""
from pathlib import Path
import os,sys,time,hashlib,json,copy
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
src=Path(__file__).resolve().parent
out=Path(sys.argv[2]).resolve()
assert out!=src and not (out/'matched.npz').exists(), 'Supply a fresh output directory'
out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(src))
import numpy as np
import torch
import portable as m
torch.set_num_threads(2)
dev=torch.device('cuda:0')

from solver import ObjectiveHead,diagonal_blocks
now=time.perf_counter_ns
_,signed,(mask,ix,owners,_),sc,wt,pins=m.read_inputs()
rr=m.REGIONS
sd=np.array([signed[r][1]['plan']['fixed_score_std'] for r in rr])
ncell=np.array([mask[r].sum() for r in rr])
assert ncell.sum()==112280 and len(owners)==70466
protocol=dict(date='2026-12-13',name='Original-S 2024 four-arm controlled replay',arms=['A zero residual','B unconstrained','C radial only','D deployed dual'],readout=['projection primary','half-consensus sensitivity'],n=337,h=30,history_days=45,release_delay=0,issue0=str(m.ISSUES[0]),end=str(m.DAYS[-1]),regions=list(rr),channels=list(m.clean.cube.CHANNELS),cells=ncell.tolist(),score_sd=sd.tolist(),nboot=2000,blocks=[30,60],seed='2026+length',pairs=['BA','CB','DC','DB','DA'],archived_weights={r:wt[r]['sha256'] for r in rr},torch=torch.__version__,cpu_threads=torch.get_num_threads(),device=torch.cuda.get_device_name(),code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),cost='sum of CPU finish_day calls across 48 heads per feedback day, excludes shared input/moment generation, seal, audit, readout, scoring and I/O. No head for A.',history='equal valid-day average pre-readout scaled MSE at block seal and final release on each of the four common training blocks. Not holdouts.')
(out/'protocol.json').write_text(json.dumps(protocol,indent=2))
print('preflight OK',rr,protocol['channels'],flush=True)
states={r:m.make_clock(r,signed[r][1],mask[r],dev) for r in rr}
# Arrays use A,B,C,D / day / window / pollutant order unless otherwise specified.
cost=np.zeros((4,367,8,6),dtype='i8')
wa=np.zeros((4,367,8,6,120))
hist=np.zeros((4,4,8,6,2))
excess=np.full((2,367,8,6,4),np.nan)
alpha=np.zeros((3,367,8,6))
grams=np.zeros((367,8,6,30,4,4))
cross=np.zeros((367,8,6,120))
sq=np.zeros((367,8,6))
mass=np.zeros_like(sq)
sse=np.zeros((2,4,366,8,6))
sae=np.zeros_like(sse)
nt=np.zeros((366,8,6))
idx={r:torch.tensor(ix[r],device=dev,dtype=torch.long) for r in rr}
keep={r:torch.tensor(np.flatnonzero(mask[r].ravel()),device=dev) for r in rr}
counts=torch.tensor(owners,device=dev,dtype=torch.float64)
bs,cs={},{}
def hook(j,k,head,b,c):
    original=head.finish_day
    def process():
        for other in (b,c):
            other.begin_day(head._day)
            other._today=head._today # read-only inside finish_day, discarded after this invocation
            other._mass=head._mass
        grams[t,j,k]=diagonal_blocks(head._today.gram,4)
        cross[t,j,k]=head._today.cross
        sq[t,j,k]=head._today.square
        mass[t,j,k]=head._mass
        callbacks=(b.finish_day,c.finish_day,original)
        for n in range(3):
            a=(n+t+j+k)%3
            fn=callbacks[a]
            start=now()
            fraction=fn()
            cost[1+a,t,j,k]=now()-start
            alpha[a,t,j,k]=fraction
        if (t+1)%90==0:
            c.seal_anchor(str(day.toordinal()),.001)
        for a,h in enumerate((b,c,head),1):
            wa[a,t,j,k]=h._weights
        return alpha[2,t,j,k]
    return process
for j,r in enumerate(rr):
    cl,ad=states[r]
    def make(n):
        return [ObjectiveHead(4,horizon=h.horizon,discount=.98,ridge=1.,max_anchors=n,label_lag=0,optimize=False) for h in ad.heads]
    bs[r]=make(0)
    cs[r]=make(4)
    for k,h in enumerate(ad.heads):
        h.finish_day=hook(j,k,h,bs[r][k],cs[r][k])
def audit(j,r):
    for k,(b,c,d) in enumerate(zip(bs[r],cs[r],states[r][1].heads)):
        assert len(b._anchors)==0 and len(c._anchors)==len(d._anchors)==(t+1)//90
        assert np.array_equal(b._gram,d._gram) and np.array_equal(c._cross,d._cross)
        for u,(ca,da) in enumerate(zip(c._anchors,d._anchors)):
            for v,(h,anc) in enumerate(((c,ca),(d,da))):
                e=anc.moments.mse(h._weights)-anc.limit
                excess[v,t,j,k,u]=e
                assert e<=1e-9
            if (t+1)==90*(u+1) or t==366:
                assert np.array_equal(ca.moments.gram,da.moments.gram)
                assert np.array_equal(ca.moments.cross,da.moments.cross) and ca.moments.square==da.moments.square
                for a in range(4):
                    hist[a,u,j,k,int(t==366)]=da.moments.mse(wa[a,t,j,k])
@torch.no_grad()
def issue(j,r,f):
    cl,ad=states[r]
    entry=ad.pending[day.toordinal()]
    assert m.clean.cube.physical_hash(f)==sc[r][m.RAW]['issue_receipts'][t]['original_signed_f32_sha256'], (t,r,'signed')
    raw=[entry.base]
    for a in (1,2):
        coeff=torch.as_tensor(wa[a,t,j].reshape(6,30,4).transpose(1,0,2),device=dev)
        raw.append((entry.base+ad.scale*(entry.features*coeff[:,:,None,None,:]).sum(-1)).float())
    raw.append(torch.as_tensor(f,device=dev))
    values=torch.stack(raw).flatten(-2).index_select(-1,keep[r])
    return values.clamp_min_(0)
@torch.no_grad()
def score(values):
    # Evaluation is isolated from the feedback path. The caller issues all arms before scoring.
    total=torch.zeros((4,30,6,len(owners)),device=dev,dtype=torch.float64)
    for r in rr:
        i=idx[r]
        total[...,i]=total.index_select(-1,i)+values[r].double()
    total.div_(counts)
    for j,r in enumerate(rr):
        y=torch.tensor(states[r][0]._provider.scorer_truth(day),device=dev).flatten(-2).index_select(-1,keep[r]).double()
        proj=values[r].double()
        half=(proj+.5*(total.index_select(-1,idx[r])-proj)).float()
        grid=m.clean.native.field(half[3].cpu().numpy(),mask[r])
        assert m.clean.cube.physical_hash(grid)==sc[r][m.HALF]['issue_receipts'][t]['original_signed_f32_sha256'],(r,t,'half')
        for q,p in enumerate((proj,half)):
            err=p-y
            sse[q,:,t:t+30,j]+=err.square().sum(-1).cpu().numpy()
            sae[q,:,t:t+30,j]+=err.abs().sum(-1).cpu().numpy()
        nt[t:t+30,j]+=ncell[j]
start=time.time()
snapshots=[]
for t,day in enumerate(m.DAYS):
    values={}
    for j,r in enumerate(rr):
        cl,ad=states[r]
        cl.release(day)
        audit(j,r)
        if t<337:
            forecast=cl.issue(day)
            values[r]=issue(j,r,forecast)
    if t<337: score(values)
    del values
    if t%10==0 or t in (1,2,89,179,269,336,359,366):
        row=dict(index=t,date=str(day),elapsed_s=round(time.time()-start,2),peak_GiB=round(torch.cuda.max_memory_allocated()/2**30,3),signed_half_pairs_verified=min(t+1,337)*8,accepted=sum(h.dual_accepted for cl,ad in states.values() for h in ad.heads))
        print(row,flush=True)
        snapshots.append(row)
        (out/'progress.json').write_text(json.dumps(snapshots,indent=1))
np.savez_compressed(out/'matched.npz',sse=sse,sae=sae,n=nt,history=hist,excess=excess,cost_ns=cost,sd=sd)
np.savez_compressed(out/'day_statistics.npz',gram=grams,cross=cross,square=sq,mass=mass,weights=wa[1:],steps=alpha)
checks={}
for j,r in enumerate(rr):
    cl,ad=states[r]
    trace=cl.finish()
    diag=ad.diagnostics()
    expected=json.loads((src/'checks.json').read_text())[r]
    assert sum(diag['dual_accepted'])==expected['dual_accepted'] and sum(diag['dual_attempts'])==expected['dual_attempts']
    assert all(trace[k]==v for k,v in expected['trace'].items())
    checks[r]=dict(signed_and_half_hash_match=337,dual_and_clock_counts_match=True,dual_accepted=sum(h.dual_accepted for h in ad.heads),dual_attempts=sum(h.dual_attempts for h in ad.heads),trace={k:v for k,v in trace.items() if 'sha' in k})
assert np.isfinite(sse).all() and np.isfinite(sae).all() and np.all(nt>0) and nt.sum()==6810904800
assert (np.isfinite(excess).sum(axis=(1,2,3,4))==27456).all()
per=(np.sqrt(sse.sum(2)/nt.sum(0))/sd).mean(-1)
for q,name in enumerate([m.PROJECTED,m.HALF]):
    ref=np.array([sc[r][name]['standardized_macro_RMSE'] for r in rr])
    print(name,per[q,3],ref,flush=True)
    assert np.allclose(per[q,3],ref,rtol=0,atol=1e-7)
(out/'checks.json').write_text(json.dumps(checks,indent=2))
print('MATCHED COMPLETE',per.mean(-1),flush=True)

for key,obs in np.load(src/'matched.npz').items():
    if key!='cost_ns':np.testing.assert_allclose(np.load(out/'matched.npz')[key],obs,rtol=1e-10,atol=1e-12)
print('Portable results verified')
