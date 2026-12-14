"""Independent reductions for the withheld forecasts and the rate sensitivity."""
import csv,json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
def rows(name):
    with (root/(name+'.csv')).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))
def close(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=1e-11)
with np.load(root/'scores.npz',allow_pickle=False) as source:
    x=source['issued']
    r=source['readouts']
    arms=source['arms']
    labels=source['labels']
    species=source['species']
assert x.shape==(4,8,14,30,6) and r.shape==(4,8,2,6)
metadata=json.loads((root/'summary.json').read_text(encoding='utf8'))
f=rows('verified_frames')
assert len(f)==metadata['archive_target_hash_pairs_verified']==1376
for i,arm in enumerate(arms):
    result=metadata['equal_window_channel_target_lead_scaled_mse'][arm]
    close(x[i].mean(),result['issued'])
    close(r[i].mean((0,2)),[result['drain'],result['end']])
    for j in range(1,9):
        window=[row for row in f if int(row['id'])==j and row['arm']==arm]
        assert len(window)==43 and sum(int(z['last_lead'])-int(z['first_lead'])+1 for z in window)==420
assert len({(z['id'],z['issue'],z['mask_sha256'],z['target_frame_sha256']) for z in f})==43*8
for i in (0,2):
    gap=x[i+1]-x[i]
    print(arms[i+1], 'minus capacity zero, issued and first reassessment',gap.mean(),(r[i+1,:,0]-r[i,:,0]).mean(),
          'favorable dates',sum(gap.mean((0,2,3))<0),'favorable windows',sum(gap.mean((1,2,3))<0))
v=rows('validation_rates')
for rate in [.001,.003,.010]:
    vals=[float(m['validation_nRMSE']) for m in v if float(m['online_lr'])==rate]
    assert len(vals)==8
    print(rate,'STBP mean validation nRMSE',np.mean(vals))
cols='MSE RMSE MAE MAPE WAPE NMB R2 CORR IOA PSNR SSIM'.split()
m={z['window']:z for z in rows('matched_rates')}
assert len(m)==8
for name in ['original_STBP_nRMSE','sensitivity_STBP_nRMSE','Ridge_dual_nRMSE']+cols:
    print(name,np.mean([float(z[name]) for z in m.values()]))
roster=rows('window_scores')
methods=sorted(set(z['system'] for z in roster))
assert len(roster)==216 and len(methods)==27
for rate in ['0.010','0.001']:
    ranks=[]
    for label in labels:
        data={z['system']:z for z in roster if z['window']==label}
        assert 'stbp' in methods
        if rate=='0.001':data['stbp']=m[label]
        for col in cols:
            loss=np.array([float(data[method][col]) for method in methods])
            if col=='NMB':loss=abs(loss)
            if col in cols[6:]:loss*=-1
            ranks.append(1+(loss[:,None]<loss[None,:]-1e-12).sum(axis=0))
    ranks=np.array(ranks)
    records=[z for z in rows('rank_sensitivity') if z['stbp_rate']==rate]
    assert len(records)==27
    for z in records:
        s=ranks[:,methods.index(z['system'])]
        assert (s.sum(),(s==1).sum(),(s<=2).sum())==tuple(int(z[k]) for k in ['rank_sum','first','top_two'])
        close(s.mean(),float(z['mean_rank']))
    print(rate,'checked ranks for all 27 systems')
with np.load(root/'updates.npz',allow_pickle=False) as z:
    scales=rows('scales')
    order=[6,5,8,7,2,1,4,3]
    s=np.array([[float(next(row['warm_sd'] for row in scales if int(row['id'])==i and row['species']==c)) for c in species] for i in order])
    close(s,z['sd'])
    for beta in ['0.5','1.0']:
        tr=[row for row in rows('ozone') if row['beta']==beta]
        for col in ['true_high','miss_to_miss','miss_to_hit','hit_to_miss','hit_to_hit','net_new_misses']:
            assert sum(int(row[col]) for row in tr[:-1])==int(tr[-1][col])
        for row in tr:
            assert int(row['net_new_misses'])==int(row['hit_to_miss'])-int(row['miss_to_hit'])
    print('Warm scales and day-30 ozone transitions verified.')
