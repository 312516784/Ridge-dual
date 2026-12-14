"""Path-independent Original-S replay loader. The experimental fixture is supplied explicitly."""
from pathlib import Path
from datetime import date,timedelta
from types import SimpleNamespace
import hashlib,json,sys,numpy as np,torch
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'inputs'))
from audit_original_inputs import REGIONS as natural_order
from features import FeatureState
import base_math
from day_clock import SelectedLiveClock
from matched_adapter import RidgeDualAdapter
def read(path):
    return json.loads(path.read_text(encoding='utf8'))
conf=read(root/'protocol.json')
REGIONS=conf['regions']
DAYS=[date(2023,12,31)+timedelta(days=i) for i in range(367)]
ISSUES=DAYS[:337]
RAW,PROJECTED,HALF='signed_ridge_dual','nonnegative_projection','half_consensus'
def physical_hash(v):
    return hashlib.sha256(np.ascontiguousarray(v,dtype='<f4').view('u1')).hexdigest()
def field(v,support):
    a=np.full((30,6,128,128),np.nan,'<f4')
    a[...,support]=v
    return a
clean=SimpleNamespace(cube=SimpleNamespace(physical_hash=physical_hash,CHANNELS=conf['channels']),native=SimpleNamespace(field=field))
def read_inputs():
    global cube,domain,grids
    with np.load(sys.argv[1],allow_pickle=False) as z:
        cube,domain,grids=z['field'],z['land'],z['grid']
        expected=read(root.parent/'inputs'/'canonical_hashes.json')
        assert physical_hash(cube)==expected['field']
        for name,arr in [('grid',grids),('mask',domain)]:
            for rec,part in zip(expected['regions'],arr):
                assert hashlib.sha256(part.tobytes()).hexdigest()==rec[name]
    masks={r:grids[natural_order.index(r)]>=0 for r in REGIONS}
    index={r:grids[natural_order.index(r)][masks[r]] for r in REGIONS}
    count=np.bincount(np.concatenate(list(index.values())))
    signed={r:(None,dict(plan=dict(fixed_score_std=conf['score_sd'][j]))) for j,r in enumerate(REGIONS)}
    weights={r:dict(sha256=conf['archived_weights'][r]) for r in REGIONS}
    return None,signed,(masks,index,count,None),read(root/'issue_hashes.json'),weights,None
class Series:
    def __init__(self,i):
        s=self.evaluation_support=grids[i]>=0
        self.physical=np.full((411,6,128,128),np.nan,'<f4')
        self.physical[...,s]=cube[...,grids[i][s]]
    def inputs(self,d):
        i=(d-DAYS[0]).days
        return self.physical[i:i+45]
    def scorer_truth(self,d):
        i=(d-DAYS[0]).days
        return self.physical[i+45:i+75]
    def released(self,d):return self.physical[44+(d-DAYS[0]).days]
class Frozen:
    horizon,pollutants=30,6
    def __init__(self,r,dom,device):
        cp=root.parent/'input_weights'/r/'best.npz'
        assert hashlib.sha256(cp.read_bytes()).hexdigest()==conf['archived_weights'][r]
        self.domain=dom
        with np.load(cp,allow_pickle=False) as z:
            self.mu,self.sd=z['mean'],z['std']
            self.w=torch.as_tensor(z['weights'],device=device)
            self.c=torch.as_tensor(z['calibration'],device=device)
            self.state=FeatureState(dom,self.mu,self.sd,lookback=45)
            self.season=base_math.restore_seasonal(z,dom,self.mu,self.sd,DAYS[0].toordinal()-44)
        self.warm_mean=torch.as_tensor(self.mu,dtype=torch.float32,device=device)
        self.warm_std=torch.as_tensor(self.sd,dtype=torch.float32,device=device)
    def forecast(self,o,rows):
        for day,v in zip(range(o-44,o+1),rows) if o==DAYS[0].toordinal() else [(o,rows[-1])]:
            self.state.push(v)
            self.season.push(day,v,learn=False)
        packet=self.state.packet(o)
        return base_math.predict(packet,self.w,self.c,self.season.packet(o,packet),self.mu,self.sd,self.domain.shape).float()
def make_clock(r,_,mask,device):
    i=natural_order.index(r)
    model=Frozen(r,domain[i],device)
    h=RidgeDualAdapter(model,domain[i])
    return SelectedLiveClock(Series(i),h,ISSUES),h
