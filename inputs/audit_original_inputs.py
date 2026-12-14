"""Audit the processed CHAP inputs on a CPU. No network access or learning.

python audit_original_inputs.py DATASET --out audit [--checkpoints BASE_ROOT]
DATASET contains sw/ and east/. BASE_ROOT contains <side>/<tile>/best.npz.
Uses base_selection.csv if the original validation.json is unavailable.
Requires numpy, netCDF4.
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import netCDF4
import numpy as np

SPECIES = ('PM2.5','PM10','O3','NO2','SO2','CO')
REGIONS = ('sw/NorthWest','sw/NorthEast','sw/SouthWest','sw/SouthEast',
           'east/NorthWest','east/NorthEast','east/SouthWest','east/SouthEast')
LABELS = ('Mountains','Basin','Plateau','River valley','Alluvial plain',
          'Coast','Lakes','Coastal cities')
HOLES = {5:[(82,124)],6:[(82,60)],8:[(82,99),(82,100),(82,101),(93,84),(94,84),(94,85)]}
SUPPORTS = (15070,15876,11810,13684,15788,11368,16129,12555)
START = dt.date(2020,1,1)
WARM = (dt.date(2023,1,1)-START).days
TEST = (dt.date(2024,1,1)-START).days
T = (dt.date(2025,1,1)-START).days
EXAMPLE = dt.date(2024,6,16)
DATES = [START + dt.timedelta(days=j) for j in range(T)]


def checksum(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def digest(b):
    return hashlib.sha256(b).hexdigest()


def write_csv(out,name,rows):
    with (out / name).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main(data,out,checkpoints):
    out.mkdir(exist_ok=True,parents=True)
    masks, variables, visits, scales, fits, bounds, example, validation = [],[],[],[],[],[],[],[]
    lookup={}
    ids=[]
    spatial=[]
    seen=[]
    for n,(reg,label,count) in enumerate(zip(REGIONS,LABELS,SUPPORTS),1):
        side,corner=reg.split('/')
        p=data / side / f'master_land_mask_{corner}.nc'
        with netCDF4.Dataset(p) as ds:
            lon=ds['lon'][:].data.astype('<f8')
            lat=ds['lat'][:].data.astype('<f8')
            land=ds['land_mask'][:].data==1
        assert land.shape==(128,128) and (np.diff(lat)>0).all() and (np.diff(lon)>0).all()
        active=land.copy()
        for i,j in HOLES.get(n,[]):
            assert land[i,j]
            active[i,j]=False
        assert active.sum()==count
        coords=[(lat[i],lon[j]) for i,j in zip(*np.where(active))]
        key=np.array([lookup.setdefault(point,len(lookup)) for point in coords],np.int32)
        assert len(np.unique(key))==len(key)
        ids.append(key)
        spatial.append((lat,lon,land,active))
        masks.append(dict(id=n,label=label,archive_id=reg,file=str(p.relative_to(data).as_posix()),
           sha256=checksum(p),land=int(land.sum()),eligible=count,
           holes_zero_based=json.dumps(HOLES.get(n,[])),lat_min=lat[0],lat_max=lat[-1],
           lon_min=lon[0],lon_max=lon[-1],coordinate_sha256=digest(lat.tobytes()+lon.tobytes()),
           land_sha256=digest(np.packbits(land.ravel()).tobytes()),
           eligible_sha256=digest(np.packbits(active.ravel()).tobytes())))
        if checkpoints:
            cp=checkpoints / reg / 'best.npz'
            val=cp.parent / 'validation.json'
            if val.exists():
                meta=json.loads(val.read_text(encoding='utf-8'))
                val_sha=checksum(val)
            else:
                with Path(__file__).with_name('base_selection.csv').open(encoding='utf-8') as f:
                    ref=list(csv.DictReader(f))[n-1]
                assert int(ref['id'])==n and ref['label']==label
                meta=dict(Region=reg,samples=int(ref['validation_issues']),
                    checkpoint_sha256=ref['file_sha256'],train_samples=int(ref['train_issues']),
                    selection=ref['selection'],selected_checkpoint_date=ref['selected'],
                    candidates={str(k)+'-12-31':float(ref['mse_'+str(k)]) for k in range(2020,2023)})
                val_sha=ref['validation_sha256']
            ck=checksum(cp)
            assert ck==meta['checkpoint_sha256'] and meta['Region']==reg and meta['samples']==336
            chosen=min(meta['candidates'],key=meta['candidates'].get)
            with np.load(cp,allow_pickle=False) as weights:
                assert chosen==str(weights['fitted_through'])==meta['selected_checkpoint_date']
                assert weights['weights'].shape==(30,72,6) and weights['calibration'].shape==(30,6,5)
                assert all(np.isfinite(weights[k]).all() for k in ['weights','calibration','mean','std','seasonal_mean','seasonal_confidence'])
                scales.append((weights['mean'],weights['std']))
                fits.append(dict(id=n,label=label,selected=chosen,train_issues=meta['train_samples'],
                     validation_issues=meta['samples'],selection=meta['selection'],
                     **{'mse_'+year[:4]:value for year,value in sorted(meta['candidates'].items())},
                     file_sha256=ck,validation_sha256=val_sha,
                     direct_columns=weights['weights'].size,combiner_coefficients=weights['calibration'].size,
                     seasonal_arrays=weights['seasonal_mean'].size+weights['seasonal_confidence'].size))
    owners=Counter(np.concatenate(ids).tolist())
    assert len(lookup)==70466 and sum(map(len,ids))==112280
    write_csv(out,'masks.csv',masks)
    if fits:write_csv(out,'base_selection.csv',fits)
    for species_index,species in enumerate(SPECIES):
        # Compare each extra window copy with the first owner, once per date on S.
        # Timestamps do not receive issue multiplicity here.
        reference=np.empty((len(lookup),T),dtype='<f4')
        present=np.zeros(len(lookup),bool)
        for n,(reg,label,key,geo) in enumerate(zip(REGIONS,LABELS,ids,spatial),1):
            side,corner=reg.split('/')
            region='east_china' if side=='east' else 'southwest_china'
            p=data / side / f'CHAP_{species}_D1K_20200101-20241231_{region}_{corner}.nc'
            lat,lon,land,active=geo
            with netCDF4.Dataset(p) as ds:
                time=ds['time']
                days=netCDF4.num2date(time[:],time.units,calendar=time.calendar)
                assert [dt.date(t.year,t.month,t.day) for t in days]==DATES
                assert np.array_equal(ds['lat'][:],lat) and np.array_equal(ds['lon'][:],lon)
                var=ds[species]
                assert var.dimensions==('time','lat','lon') and var.shape==(T,128,128)
                raw=np.asarray(np.ma.filled(var[:],np.nan),dtype='<f4')
                assert np.isfinite(raw[:,land]).all() and (raw[:,~land]==0).all()
                first=re.search(r'CHAP_[\w.]+_D1K_20200101_V\d+\.nc',ds.history).group()
                bounds=re.search(r'sellonlatbox,([0-9.,]+)',ds.history).group(1)
                unit=var.units.replace('\ufffd','?')
                item=dict(id=n,label=label,species=species,
                     file=str(p.relative_to(data).as_posix()),bytes=p.stat().st_size,sha256=checksum(p),
                     first_source=first,clip_bounds=bounds,days=len(days),time_units=time.units,calendar=time.calendar,
                     native_dtype=str(var.dtype),raw_unit_string=unit,
                     analysis_units=('mg/m^3' if species=='CO' else 'ug/m^3'),
                     description=getattr(var,'long_name',''),time_zone_in_metadata=('Beijing GMT+8' if 'GMT+8' in getattr(var,'comment','') else 'unspecified'))
            variables.append(item)
            warm=raw[:WARM,land].astype('float64',order='C')
            rng=np.random.default_rng(2021+species_index)
            index=rng.choice(np.arange(warm.size),size=min(65536,warm.size),replace=False)
            p90=float(np.float32(np.quantile(warm.ravel()[index].astype('float32'),.90)))
            mu=warm.mean()
            sd=max(warm.std(),1e-6)
            if checkpoints:
                cmean,cstd=(v[species_index] for v in scales[n-1])
                np.testing.assert_allclose([mu,sd],[cmean,cstd],rtol=1.e-11,atol=1.e-11)
                validation.append(dict(id=n,label=label,species=species,warm_mean=mu,warm_sd=sd,
                    checkpoint_mean=cmean,checkpoint_sd=cstd,n_warm=warm.size,
                    p90_binary32=p90,p90_seed=2021+species_index,p90_sample_size=index.size))
            del warm
            current=raw[:,active].T
            other=present[key]
            crossed=reference[key[other]]-current[other]
            for era,slices in [('2020-2022',slice(0,WARM)),('2023',slice(WARM,TEST)),('2024',slice(TEST,T))]:
                v=crossed[:,slices]
                visits.append(dict(id=n,label=label,species=species,period=era,
                    repeated_sites=int(other.sum()),comparisons=v.size,
                    unequal=int(np.count_nonzero(v)),max_abs_diff=float(abs(v).max(initial=0))))
            present[key]=True
            reference[key[~other]]=current[~other]
            for delay in (0,2,7):
                stop=(EXAMPLE-START).days-delay+1
                sample=np.ascontiguousarray(raw[stop-45:stop,active],dtype='<f4')
                example.append(dict(issue=EXAMPLE.isoformat(),lag=delay,id=n,label=label,species=species,
                     source_file=item['file'],start=DATES[stop-45].isoformat(),end=DATES[stop-1].isoformat(),
                     target_start=(EXAMPLE+dt.timedelta(days=1)).isoformat(),
                     target_end=(EXAMPLE+dt.timedelta(days=30)).isoformat(),
                     eligible_values=sample.size,ordered_45_day_values_sha256=digest(sample.tobytes())))
            del current,crossed,raw
        assert present.all()
        del reference
        print('Completed',species,flush=True)
    write_csv(out,'input_files.csv',variables)
    write_csv(out,'overlap.csv',visits)
    write_csv(out,'issue_example.csv',example)
    if validation:write_csv(out,'warm_scales.csv',validation)
    summary={'files':len(variables),'masks':len(masks),'dates_per_file':T,
             'window_positions':sum(SUPPORTS),'unique_sites':len(lookup),
             'sites_per_owner_count':dict(sorted(Counter(owners.values()).items()))}
    for era in ['2020-2022','2023','2024']:
        subset=[r for r in visits if r['period']==era]
        summary[era]={'comparisons':sum(r['comparisons'] for r in subset),
                      'mismatches':sum(r['unequal'] for r in subset),
                      'max_abs_difference':max(r['max_abs_diff'] for r in subset)}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('data',type=Path)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--checkpoints',type=Path)
    ns=ap.parse_args()
    main(ns.data,ns.out,ns.checkpoints)
