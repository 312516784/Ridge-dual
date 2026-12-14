"""CPU reference for the 2024 frozen base. Reads only the required input records.
The first issue has zero online coefficients. That makes it an independent check
against the raw initial Ridge-dual forecast. Later base and signed fields differ.
"""
import argparse
import csv
from datetime import date, timedelta
from pathlib import Path

import netCDF4
import numpy as np

from audit_original_inputs import (REGIONS,LABELS,SPECIES,HOLES,START,checksum,
                                   digest,write_csv)
from features import FeatureState
from seasonal import SeasonalState,_Slot

HERE=Path(__file__).resolve().parent
FIRST=date(2023,12,31)
LAST=date(2024,12,1)
DAY=timedelta(days=1)


def load_history(data,n,first,last):
    """Read the original registered domain O and the physical fields on S."""
    side,corner=REGIONS[n-1].split('/')
    parent='east_china' if side=='east' else 'southwest_china'
    with netCDF4.Dataset(data/side/f'master_land_mask_{corner}.nc') as mask:
        land=mask['land_mask'][:].data==1
    active=land.copy()
    for i,j in HOLES.get(n,[]):
        active[i,j]=False
    indexes=slice((first-START).days,(last-START).days+1)
    cube=[]
    for sp in SPECIES:
        src=data/side/f'CHAP_{sp}_D1K_20200101-20241231_{parent}_{corner}.nc'
        with netCDF4.Dataset(src) as ds:
            field=np.asarray(np.ma.filled(ds[sp][indexes],np.nan),dtype='<f4')
        assert np.all(np.isfinite(field[:,active]))
        cube.append(np.where(active,field,np.float32(np.nan)))
    return land,active,np.stack(cube,axis=1)


class FrozenBase:
    def __init__(self,cp,land,start):
        with np.load(cp,allow_pickle=False) as z:
            self.w=z['weights']
            self.c=z['calibration']
            self.mu=z['mean']
            self.sd=z['std']
            self.state=FeatureState(land,self.mu,self.sd,lookback=45)
            self.season=SeasonalState(land,self.mu,self.sd)
            self.season._first_observed=int(z['first_observed']) or None
            self.season._observed_days=int(z['observed_days'])
            self.season._slots=[_Slot(s,c) for s,c in zip(z['seasonal_mean'],z['seasonal_confidence'])]
            self.season._last_day=start.toordinal()-1

    def push(self,daily_field,stamp):
        self.state.push(daily_field)
        self.season.push(stamp.toordinal(),daily_field,learn=False)

    def issue(self,day):
        """Return [lead, pollutant, lat, lon] in physical units with NaNs outside S."""
        t=day.toordinal()
        packet=self.state.packet(t)
        seasonal=self.season.packet(t,packet)
        design=packet.design.astype(np.float64)
        corr=design@self.w.transpose(1,0,2).reshape(72,180)
        corr=corr.reshape(-1,30,6).transpose(1,0,2)
        ref=np.stack([seasonal.baseline(h) for h in range(1,31)]).astype(np.float64)
        direct=ref+corr
        p=packet.baseline.astype(np.float64)[None]
        supported=packet.supported[None]
        mass=np.maximum(supported.sum(axis=1,keepdims=True),1)
        def avg(field):
            return np.where(supported,field,0.).sum(axis=1,keepdims=True)/mass
        dp=p-direct
        dr=ref-direct
        pd=avg(p)-avg(direct)
        rd=avg(ref)-avg(direct)
        coefficients=self.c[:,None,:,:]
        z=(direct+coefficients[...,0]*pd+coefficients[...,1]*rd+
           coefficients[...,2]*(dp-pd)+coefficients[...,3]*(dr-rd)+coefficients[...,4])
        values=np.where(supported,np.maximum(z*self.sd+self.mu,0.),np.nan)
        return np.ascontiguousarray(values.transpose(0,2,1).reshape(30,6,128,128),dtype='<f4')


def example(data,weights,out,issue=FIRST,captures=None,save=False):
    assert FIRST<=issue<=LAST
    if captures is not None and issue!=FIRST:
        raise ValueError('Only the first signed issue equals the frozen base by construction.')
    out.mkdir(exist_ok=True,parents=True)
    with (HERE/'model_inventory.csv').open(encoding='utf-8') as f:
        inventory=list(csv.DictReader(f))
    rows=[]
    for n,tile in enumerate(REGIONS,1):
        rec=inventory[n-1]
        cp=weights/tile/'best.npz'
        assert checksum(cp)==rec['replay_2024_sha256']
        begin=FIRST-44*DAY
        land,active,fields=load_history(data,n,begin,issue)
        model=FrozenBase(cp,land,begin)
        for k,field in enumerate(fields):
            model.push(field,begin+k*DAY)
        pred=model.issue(issue)
        assert np.all(np.isfinite(pred[:,:,active])) and np.all(np.isnan(pred[:,:,~active]))
        sha=digest(pred.tobytes())
        row=dict(id=n,label=LABELS[n-1],issue=str(issue),eligible_predictions=int(np.isfinite(pred).sum()),
                 cpu_sha256=sha)
        if issue==FIRST:
            row['recorded_signed_sha256']=rec['signed_first_sha256']
            row['matches_recorded_bytes']=int(sha==rec['signed_first_sha256'])
        if captures is not None:
            ref=np.load(captures/tile.replace('/','_')/'forecast.npy',allow_pickle=False,mmap_mode='r')[0]
            assert digest(ref.tobytes())==rec['signed_first_sha256']
            delta=ref[:,:,active].astype(np.float64)-pred[:,:,active]
            row['unequal_values']=np.count_nonzero(delta)
            row['max_abs_difference']=np.max(np.abs(delta))
            row['mean_abs_difference']=np.mean(np.abs(delta))
        if save:
            np.save(out/f'base_{n}_{issue}.npy',pred,allow_pickle=False)
        rows.append(row)
        print(n,row,flush=True)
    write_csv(out,f'base_{issue}.csv',rows)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('data',type=Path)
    ap.add_argument('--weights',type=Path,default=HERE.parent/'input_weights')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--issue',type=date.fromisoformat,default=FIRST)
    ap.add_argument('--captures',type=Path,help="Optional original archive with subdirectories side_corner.")
    ap.add_argument('--save',action='store_true')
    ns=ap.parse_args()
    example(ns.data,ns.weights,ns.out,ns.issue,ns.captures,ns.save)
