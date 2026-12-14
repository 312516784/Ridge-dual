"""Check case statements and clean scorecards against exported aggregates."""
from pathlib import Path
import csv,numpy as np
d=Path(__file__).resolve().parent
def read(name):
    with (d/(name+'.csv')).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def close(x,y):np.testing.assert_allclose(x,y,rtol=1e-9,atol=1e-10)
data=read('spatial_cases')
assert len(data)==960
index={(i['issue'],i['window'],i['species'],int(i['lead']),i['readout']):i for i in data}
assert len(index)==len(data)
def get(window,c,lead,method='half',date='2024-06-16'):
    return index[date,window,c,lead,method]
for h in (1,7,15,30):
    u,v=[get(j,'NO2',h) for j in ['Mountains','Coastal cities']]
    assert float(v['rmse'])>float(u['rmse'])
    assert (float(v['pearson_r'])>float(u['pearson_r']))==(h!=7)
    print('NO2 lead, R (Mountains and Coastal cities), RMSE',h,u['pearson_r'],v['pearson_r'],u['rmse'],v['rmse'])
s=get('Coast','PM2.5',1,'half','2024-01-29')
assert int(s['true_high'])==8556 and int(s['n'])==11368
labels=np.load(d/'scores.npz',allow_pickle=False)['labels']
wins=sum(float(get(w,'O3',14)['rmse'])<float(get(w,'O3',14,'projection')['rmse']) for w in labels)
assert wins==4
for row in read('shared_pm25'):
    assert abs(float(row['median_projected'])/2-float(row['median_half']))<1e-5
leads=read('lead_scores')
assert len(leads)==2880
arm=['nonnegative_projection','half_consensus']
j={(q['region'],q['pollutant'],int(q['lead']),q['arm']):q for q in leads}
assert len(j)==len(leads)
for row in leads:
    close(float(row['nrmse']),np.sqrt(float(row['squared_error_sum'])/int(row['count']))/float(row['warm_sd']))
    close(float(row['p90_nmae']),float(row['high_absolute_error_sum'])/int(row['target_high_count'])/float(row['warm_sd']))
for h in range(1,8):
    u,v=[j['Coast','NO2',h,a] for a in arm]
    assert float(v['nrmse'])<float(u['nrmse']) and float(v['p90_nmae'])>float(u['p90_nmae'])
    u,v=[j['Alluvial plain','NO2',h,a] for a in arm]
    assert float(v['p90_nmae'])<float(u['p90_nmae'])
for score in ['nrmse','p90_nmae']:
    exceptions=[]
    for c in ['PM2.5','PM10','O3','NO2','SO2','CO']:
        for h in range(1,31):
            x,y=[np.mean([float(j[w,c,h,a][score]) for w in labels]) for a in arm]
            if x<=y: exceptions.append((c,h))
    print('non-improvements at equal window weights',score,exceptions)
    assert exceptions==([] if score=='nrmse' else [('SO2',2)])
with np.load(d/'updates.npz',allow_pickle=False) as q:
    for a,b in [(0,91),(91,182),(182,274),(274,366)]:
        nrmse=(np.sqrt(q['sse'][0,:,a:b].sum(1)/q['n'][a:b].sum(0))/q['sd']).mean((1,2))
        print('target days',a+1,b,'projected D-B, D-C in thousandths',1000*(nrmse[3]-nrmse[1:3]))
print('All selected case checks passed.')

def verify_rank(t):
    scores=np.array([float(t[k]) for k in ['Ridge-dual half-consensus','STBP','ADAPT-Z','COSA']])
    if t.get('Metric')=='NMB':scores=abs(scores)
    if t.get('Metric') in ['R2','CORR','IOA','PSNR','SSIM']:scores=-scores
    rank=1+(scores<scores[0]-1e-12).sum()
    assert rank==int(t['Ridge rank, 4 methods']),t
    return rank
t=read('perturbation_ranks')
for i in range(1,9):
    records=[r for r in t if int(r['intervention'])==i]
    rank=np.array(list(map(verify_rank,records)))
    assert (rank<=2).sum()==85 and all(r['Metric']=='NMB' for k,r in zip(rank,records) if k!=1)
    print(i,'first, top two',(rank==1).sum(),(rank<=2).sum())
assert sum(verify_rank(r)==1 for r in t)==666
t=read('high_ranks')
for pooled,expected in [(True,(384,281,360)),(False,(1152,769,1034))]:
    ranks=np.array([verify_rank(r) for r in t if (r['Lead days']=='1–30')==pooled])
    assert (len(ranks),(ranks==1).sum(),(ranks<=2).sum())==expected
print('All intervention ranks verified.')

days=read('coast_high')
assert len(days)==366
peak=max(days,key=lambda x:int(x['high_count']))
assert (peak['target_date'],peak['high_count'])==('2024-01-30','8556')
assert sum(x['high_count']==peak['high_count'] for x in days)==1
train=read('training')
epochs=read('epoch_logs')
for info in train:
    candidates={int(e['epoch']):float(e['validation_value']) for e in epochs if e['window']==info['window'] and e['method']=='FieldForecaster' and e['validation_value']}
    assert sorted(candidates)==[1,3,5] and min(candidates,key=candidates.get)==int(info['FieldForecaster_selected'])
    close(min(candidates.values()),float(info['FieldForecaster_validation_physical_MSE']))
assert len(train)==8
totals=read('spatial_sums')
for rec in totals:
    close(np.sqrt(float(rec['sse'])/float(rec['n']))/float(rec['warm_sd']),float(rec['nrmse']))
for rec in read('spatial'):
    filt=[t for t in totals if (t['scope'],t['beta'])==(rec['scope'],rec['beta'])]
    for kind,measure in [(True,'mean_unique_map_nrmse'),(False,'mean_window_nrmse')]:
        val=[float(t['nrmse']) for t in filt if (t['product']=='Unique sites')==kind]
        assert len(val)==(6 if kind else 48)
        close(np.mean(val),float(rec[measure]))
print('Unique peak date, frozen checkpoint selections and unique-map scales passed.')

from datetime import date,timedelta
calendar=[date(2020,1,1)+timedelta(days=i) for i in range(1096)]
retained=[calendar[i].year for i in range(45,len(calendar)-29) if calendar[i].year==calendar[i+29].year]
assert [retained.count(k) for k in range(2020,2023)]==[292,336,336]
counts=read('solver_counts')
fractions=np.load(d/'step_fractions.npz',allow_pickle=False)['radial_D']
assert fractions.shape==(366,8,6)
for i,z in enumerate(counts):
    assert (fractions[:336,i]<1-1e-12).sum()==int(z['attempts_by_last_issue'])
    assert (fractions[:,i]<1-1e-12).sum()==int(z['attempts_by_year_end'])
assert [sum(int(z[k]) for z in counts) for k in list(counts[0])[1:]]==[11248,12688,12686,2696]
print('Warm training calendar, radial step conditions and archived counts passed.')

expected=[tuple(str(calendar[i+j]) for j in (-45,-1,0,29)) for i in range(45,len(calendar)-29) if calendar[i].year==calendar[i+29].year]
assert [tuple(z.values()) for z in read('warm_calendar')]==expected
print('All 964 archived protocol calendar entries match.')

land=np.load(d/'support_mask.npz',allow_pickle=False)['land']
grid=np.load(d/'updates.npz',allow_pickle=False)['grid']
holes=read('exclusions')
assert land.shape==grid.shape==(8,128,128) and land.dtype==np.bool_
assert land.sum()==112288 and np.all(land[grid>=0]) and (grid>=0).sum()==112280
assert len(np.unique(grid[grid>=0]))==70466
assert len(holes)==8 and sum(int(i['failed_fields']) for i in holes)==192
assert len({(i['latitude'],i['longitude']) for i in holes})==7
assert set(map(tuple,np.argwhere(land & (grid<0))))=={(int(i['id'])-1,int(i['row']),int(i['column'])) for i in holes}
print('Land mask minus replay support matches all eight indexed exclusions.')

# Reconstruct the lead-one case from the full per-cell RMSE maps.
maps=np.load(d/'lead1_maps.npz',allow_pickle=False)
rm=maps['rmse']
assert rm.shape==(2,8,6,128,128)
assert np.array_equal(maps['mask'],grid>=0)
assert list(maps['arms'])==['nonnegative_projection','half_consensus']
assert np.array_equal(maps['issue_dates'].astype('datetime64[D]'),np.arange(np.datetime64('2023-12-31'),np.datetime64('2024-12-02')))
assert np.all(maps['target_dates'].astype('datetime64[D]')-maps['issue_dates'].astype('datetime64[D]')==np.timedelta64(1,'D'))
targets={(r['region'],r['arm'],r['pollutant']):r for r in read('lead_scores') if int(r['lead'])==1}
for a,w,c in np.ndindex(2,8,6):
    row=targets[maps['labels'][w],maps['arms'][a],maps['channels'][c]]
    values=rm[a,w,c][grid[w]>=0]
    assert np.all(np.isfinite(values)) and (values>=0).all() and int(row['count'])==337*len(values)
    np.testing.assert_allclose(337*np.sum(values**2),float(row['squared_error_sum']),rtol=5e-12,atol=0.)
lake,coast=[list(maps['labels']).index(label) for label in ['Lakes','Coastal cities']]
shared=(grid[lake]>=0)&np.isin(grid[lake],grid[coast])
single=(grid[lake]>=0)&~shared
assert shared.sum()==8128 and single.sum()==8001
assert np.all(np.bincount(grid[grid>=0])[grid[lake][single]]==1)
change=rm[1,lake]-rm[0,lake]
assert np.all(change[:,single]==0)
assert (change[:,shared]<0).sum(1).tolist()==[6492,7955,6101,6284,7765,1676]
assert (change[:,shared]==0).sum()==0
assert (change[:,shared]>0).sum(1).tolist()==[1636,173,2027,1844,363,6452]
assert all(int(targets['Lakes',arm,c]['count'])==5435473 for arm in maps['arms'] for c in maps['channels'])
print('96 lead-one maps match score sums. Lakes cells with lower RMSE:',(change[:,shared]<0).sum(1))
# Compute window-equal RMSE rankings in physical units, separately by pollutant.
with (d.parent/'roster/normalized.csv').open(encoding='utf8',newline='') as handle:
    records=list(csv.DictReader(handle))
methods={r['method'] for r in records}
assert len(methods)==27
for gas in maps['channels']:
    ordered=sorted((np.mean([float(r['RMSE_'+gas]) for r in records if r['method']==method]),method) for method in methods)
    pos=next(i for i,pair in enumerate(ordered) if pair[1]=='Ridge-dual')
    assert pos==(3 if gas=='SO2' else 0)
    if gas=='SO2':
        assert ordered[0][1]=='iTransformer'
        np.testing.assert_allclose([ordered[0][0],ordered[3][0]],[1.480,1.497],atol=0.0005,rtol=0)
    print(gas,'Ridge-dual rank',pos+1,'RMSE',ordered[pos][0],'best',ordered[0])
