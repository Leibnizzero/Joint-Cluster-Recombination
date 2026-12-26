"""Paper artifact entry point. See README for the two independent environments."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','LOKY_MAX_CPU_COUNT'):
    os.environ.setdefault(name,'1')
import argparse
from pathlib import Path
from src.io_utils import ROOT,DATA,TASK,verify,features,load,predname


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    sub.add_parser('verify')
    for name in ['predict','upstream','smoke','score','replay','figure','scope']:
        a=sub.add_parser(name)
        if name in ['predict','upstream','smoke','scope']:
            a.add_argument('--features',type=Path,default=ROOT/'features')
        if name in ['predict','upstream']:
            a.add_argument('--banks',type=int,nargs='+',choices=range(6),default=[0])
            a.add_argument('--tasks',nargs='+',choices=['all']+list(TASK),default=['all'])
            a.add_argument('--fresh',action='store_true',help='Use explicitly re-extracted, non-archival features')
        if name=='predict':a.add_argument('--banks-dir',type=Path,default=DATA/'banks')
        if name=='score':a.add_argument('--predictions',type=Path,required=True)
        if name!='smoke':a.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.action=='verify':
        verify()
    elif a.action in ('upstream','predict'):
        from src.predict import run_all
        run_all(a)
    elif a.action in ('score','replay'):
        from src.evaluate import main as evaluate
        if a.action=='replay':verify()
        evaluate(a)
    elif a.action in ('figure','scope'):
        from src.diagnostics import plot,scope
        a.out.mkdir(parents=True,exist_ok=False)
        if a.action=='scope':scope(a.out,a.features)
        else:plot(a.out)
    else:
        import numpy as np
        from src.predict import one,get_bank,canon,METHODS
        for t,s in [('cub2',0),('cifar2',43)]:
            f=features(t,a.features)
            d,r=one(t,0,'OmniAdapt',s,f['x'],f['ids'],get_bank(t,0,DATA/'banks'))
            ref=load(DATA/'predictions'/predname(t,0,'OmniAdapt',s))
            diff=[m for m in METHODS if not np.array_equal(canon(d[m]),canon(ref[m]))]
            print(t,s,'seconds',round(r['wall'],2),'partitions differing from reference',diff)
            if diff:raise RuntimeError('Check BLAS, library versions and solver status')
if __name__=='__main__':main()
