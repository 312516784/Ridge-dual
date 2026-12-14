"""Recreate every B/C/D daily fit using aggregated quadratic moments only."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
import argparse
from datetime import date
from pathlib import Path
import json
import numpy as np
from solver import ObjectiveHead

HERE=Path(__file__).resolve().parent

def run(only=None):
    cfg=json.loads((HERE/"protocol.json").read_text(encoding="utf8"))
    checks=json.loads((HERE/"checks.json").read_text(encoding="utf8"))
    with np.load(HERE/"matched.npz",allow_pickle=False) as d:
        history,excess=d["history"],d["excess"]
    day0=date.fromisoformat(cfg["issue0"]).toordinal()
    row,col=np.tril_indices(4)
    ix=np.arange(30)
    constraints=vectors=0
    for j,region in enumerate(cfg["regions"]):
        if only and only!=region:
            continue
        count=accepted=0
        with np.load(HERE/"moments"/(region.replace("/","_")+".npz"),allow_pickle=False) as d:
            a,x,q,m=[d[k] for k in ("tril","cross","square","mass")]
        g=np.empty((*a.shape[:-1],4,4),dtype=np.float64)
        g[...,row,col]=g[...,col,row]=a
        assert g.shape==(367,6,30,4,4) and np.all(m[1:]>=cfg["cells"][j])
        for k in range(6):
            for arm in (1,2,3):
                head=ObjectiveHead(4,horizon=30,discount=.98,ridge=1,
                                   max_anchors=0 if arm==1 else 4,label_lag=0,
                                   optimize=arm==3)
                for t in range(367):
                    head.begin_day(day0+t)
                    head._today.gram.reshape(30,4,30,4)[ix,:,ix,:]=g[t,k]
                    head._today.cross[:]=x[t,k]
                    head._today.square=q[t,k]
                    head._mass=m[t,k]
                    head.finish_day()
                    vectors+=1
                    if arm>1 and (t+1)%90==0:
                        head.seal_anchor(str(t),.001)
                    if arm>1:
                        for b,anchor in enumerate(head._anchors):
                            risk=anchor.moments.mse(head._weights)
                            err=risk-anchor.limit
                            assert abs(err-excess[arm-2,t,j,k,b])<1e-9 and err<=1e-9
                            if t+1==(b+1)*90 or t==366:
                                assert abs(risk-history[arm,b,j,k,int(t==366)])<1e-9
                            constraints+=1
                if arm==3:
                    count+=head.dual_attempts
                    accepted+=head.dual_accepted
        assert count==checks[region]["dual_attempts"] and accepted==checks[region]["dual_accepted"]
        print(region,"accepted",accepted,"of",count,flush=True)
    n=1 if only else 8
    assert vectors==6606*n and constraints==6864*n
    print("Daily state vectors computed:",vectors,"constraint checks:",constraints)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region",choices=json.loads((HERE/"protocol.json").read_text())["regions"])
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    run(args.region)
