"""Run on CPU. No network, raw grids, or checkpoints are required."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import uuid
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['PYTHONUTF8']='1'
import numpy as np
ROOT=Path(__file__).resolve().parent

def run(script,*args):
    print('Checking',script.name,flush=True)
    test=subprocess.run([sys.executable,'-B',str(script),*map(str,args)],cwd=ROOT,capture_output=True)
    if test.returncode:
        sys.stderr.buffer.write(test.stdout+test.stderr)
        raise RuntimeError(f'Check failed: {script}')

def compare(left,right):
    def rows(p):
        with p.open(encoding='utf-8-sig',newline='') as stream:
            return list(csv.reader(stream))
    a,b=rows(left),rows(right)
    assert len(a)==len(b)
    for l,r in zip(a,b):
        assert len(l)==len(r)
        for x,y in zip(l,r):
            if x!=y:
                np.testing.assert_allclose(float(x),float(y),atol=1e-10,rtol=1e-10)

def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--full',action='store_true',help='Also rerun 100,000-draw sensitivity and B/C/D fits with SciPy')
    opt=arg.parse_args()
    if not __debug__:
        raise RuntimeError('Run without optimization')
    paths=(ROOT/'SHA256SUMS').read_text(encoding='utf8').splitlines()
    for line in paths:
        digest,name=line.split('  ',1)
        f=(ROOT/name).resolve()
        assert ROOT in f.parents and hashlib.sha256(f.read_bytes()).hexdigest()==digest,name
    print(len(paths),'release files verified',flush=True)
    run(ROOT/'replay/asc_incremental.py')
    tests=sorted((ROOT/'results').rglob('*.py'))
    assert len(tests)==10
    for script in tests:
        run(script)
    tmp=Path.cwd()/('.ridge-check-'+uuid.uuid4().hex)
    tmp.mkdir()
    try:
        for name in ('matched.npz','analyse.py','protocol.json'):
            shutil.copyfile(ROOT/'replay'/name,tmp/name)
        run(tmp/'analyse.py')
        for name in ('summary','cells','history','paired'):
            compare(ROOT/'replay'/f'{name}.csv',tmp/f'{name}.csv')
        if opt.full:
            run(ROOT/'gap_check.py','--output',tmp/'gap_check.csv')
            compare(ROOT/'gap_check.csv',tmp/'gap_check.csv')
            run(ROOT/'replay/replay_heads.py')
    finally:
        for name in ("analyse.py","matched.npz","protocol.json","cells.csv","paired.csv","summary.csv","history.csv","gap_check.csv"):
            (tmp/name).unlink(missing_ok=True)
        tmp.rmdir()
    print('PASS: checksums, incremental unit tests, 10 result checks and four ablation tables.')
    if opt.full:
        print('PASS: matched gap intervals and 54,912 feasibility comparisons.')
if __name__=='__main__':
    main()
