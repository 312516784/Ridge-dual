"""Create a lossless, private 2024 fixture from the archived analysis grids.
Supply NetCDF root to rebuild. No upstream interpolation or sea filling takes place.
Supply just the fixture path to test an existing private fixture. This script and hashes
can be shared separately from CHAP concentrations and institutional files.
"""
from pathlib import Path
import csv,hashlib,json,argparse
from datetime import date,timedelta
import numpy as np
from frozen_reference import FrozenBase,load_history,REGIONS,LABELS,FIRST,HERE
from audit_original_inputs import checksum
START=FIRST-timedelta(days=44)
MANIFEST=HERE/'canonical_hashes.json'
def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view('u1')).hexdigest()
def _save_fixture(output,record,arrays,field):
    # Compare with the versioned manifest before writing any private arrays.
    if record != json.loads(MANIFEST.read_text(encoding='utf8')):
        raise ValueError("Processed data differ from the published canonical hashes")
    with output.open('xb') as stream:
        np.savez_compressed(stream,**arrays,field=field)
def build(data,output):
    import netCDF4 as nc
    if output.exists():
        raise FileExistsError(output)
    owners={}
    field=np.empty((411,6,70466),dtype='<f4')
    restored=[]
    rows=[]
    for i,tile in enumerate(REGIONS):
        land,s,physical=load_history(data,i+1,START,date(2024,12,31))
        side,corner=tile.split('/')
        with nc.Dataset(data/side/f'master_land_mask_{corner}.nc') as ds:
            lat=ds['lat'][:].data
            lon=ds['lon'][:].data
        n=len(owners)
        idx=np.array([owners.setdefault((float(lat[y]),float(lon[x])),len(owners)) for y,x in zip(*np.where(s))],dtype='i4')
        assert len(np.unique(idx))==len(idx)
        block=physical[...,s]
        assert np.array_equal(field[...,idx[idx<n]],block[...,idx<n])
        field[...,idx]=block
        grid=np.full(s.shape,-1,dtype='<i4')
        grid[s]=idx
        rows.append({'tile':tile,'grid':digest(grid),'values':digest(block),'mask':digest(land)})
        restored.append((land,grid))
    assert len(owners)==70466 and np.isfinite(field).all()
    coords=np.array(list(owners),dtype='<f8')
    arrays=dict(land=np.array([x[0] for x in restored]),grid=np.array([x[1] for x in restored]),coordinates=coords)
    record=dict(start=str(START),end='2024-12-31',order=['PM2.5','PM10','O3','NO2','SO2','CO'],field=digest(field),coordinates=digest(coords),regions=rows)
    _save_fixture(output,record,arrays,field)
def verify(output):
    rec=json.loads(MANIFEST.read_text(encoding='utf8'))
    with (HERE/'model_inventory.csv').open(encoding='utf8') as stream:
        inventory=list(csv.DictReader(stream))
    with np.load(output,allow_pickle=False) as z:
        field=z['field']
        assert digest(field)==rec['field'] and digest(z['coordinates'])==rec['coordinates']
        for i,tile in enumerate(REGIONS):
            land=z['land'][i]
            grid=z['grid'][i]
            s=grid>=0
            row=rec['regions'][i]
            assert digest(grid)==row['grid'] and digest(land)==row['mask']
            assert digest(field[...,grid[s]])==row['values']
            checkpoint=HERE.parent/'input_weights'/tile/'best.npz'
            assert checksum(checkpoint)==inventory[i]['replay_2024_sha256']
            model=FrozenBase(checkpoint,land,START)
            for k in range(45):
                a=np.full((6,128,128),np.nan,'<f4')
                a[:,s]=field[k][:,grid[s]]
                model.push(a,START+timedelta(days=k))
            pred=model.issue(FIRST)
            assert digest(pred)==inventory[i]['signed_first_sha256']
            print(LABELS[i],int(s.sum())*411*6,'round trip and first forecast PASS',flush=True)
if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("Use Python without optimization to keep the verification checks active.")
    p=argparse.ArgumentParser()
    p.add_argument('fixture',type=Path)
    p.add_argument('--build',type=Path)
    args=p.parse_args()
    if args.build: build(args.build,args.fixture)
    verify(args.fixture)
