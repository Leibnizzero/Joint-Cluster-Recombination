"""Prediction entry. This module never opens the query labels."""
from .io_utils import (ROOT,DATA,STAGES,TASK,ARMS,BANKS,CFG,METHODS,
                       predname, read,save,seal,splits,features,load,sha)
from .alignment import canon
from .recombine import run
from .classical import canonical,get_methods
from threadpoolctl import threadpool_limits
import numpy as np
import time, platform,sys,sklearn,scipy


def get_bank(t,b,folder):
    z=load(folder/f'B{b}_{t}.npz')
    assert np.array_equal(z['ids'],splits(t)['ids'])
    out={(a,s):canon(z[f'{a}_{s}'])for a in ARMS for s in BANKS[b]}
    assert len(z)==len(out)+1 and all(len(w)==TASK[t]['n'] and len(np.unique(w))==TASK[t]['k']for w in out.values())
    return out


def one(t,b,arm,seed,x,ids,bank):
    with threadpool_limits(1):
        z,stats=run(x,ids,bank,arm,seed,TASK[t]['k'],BANKS[b])
    assert np.array_equal(canon(z['P']),bank[arm,seed])
    return z,stats


def jobs(args):
    if args.tasks==['all']:
        tasks=STAGES
    else:tasks=args.tasks
    if len(set(tasks))!=len(tasks) or len(set(args.banks))!=len(args.banks):
        raise ValueError('Repeated task or seed bank')
    return tasks,args.banks


def run_all(args):
    tasks,banks=jobs(args)
    if set(tasks)-set(STAGES) and args.action=='predict':
        raise ValueError('Clustering confirmation uses S2 and S3 only.')
    if set(tasks)-set(STAGES) and banks!=[0]:
        raise ValueError('S1 and Aircraft use only bank 0.')
    if args.action=='predict' and args.banks_dir!=DATA/'banks':
        from .io_utils import checkseal
        meta=checkseal(args.banks_dir)
        assert meta['action']=='upstream' and args.fresh==meta['fresh']
        for t in tasks:
            assert sha(args.features/(t+'.npz'))==meta['feature_files'][t]
    if args.action=='predict' and args.fresh and args.banks_dir==DATA/'banks':
        raise ValueError('Regenerate the banks for re-extracted features first.')
    out=args.out
    out.mkdir(exist_ok=False,parents=True)
    meta={'action':args.action,'tasks':tasks,'banks':banks,'fresh':args.fresh,
          'protocol':sha(ROOT/'configs/protocol.json'),'feature_files':{},
          'bank_files':{},'python':platform.python_version(),'numpy':np.__version__,
          'sklearn':sklearn.__version__,'scipy':scipy.__version__,'jobs':{}}
    if args.action=='upstream':
        import torch
        from .upstream import initialize,pair
        manifest=read(ROOT/'configs/upstream.json')
        for f in manifest['files']:
            assert sha(ROOT/'upstream'/f['path'])==f['sha256'], f['path']
        torch.set_num_threads(2)
        with threadpool_limits(1,user_api='blas'):
            net,reduce,_=initialize()
    start=time.monotonic()
    for t in tasks:
        a=features(t,args.features,args.fresh)
        meta['feature_files'][t]=sha(args.features/(t+'.npz'))
        ids,x,k=a['ids'],a['x'],TASK[t]['k']
        if args.action=='predict' and 0 in banks:
            classical={'ids':ids}
            with threadpool_limits(1):
                for m,s,algo in get_methods(k,len(x)):
                    classical[f'{m}_{s}']=canonical(algo.fit_predict(x))
            np.savez_compressed(out/f'{t}_classical.npz',**classical)
        for b in banks:
            if args.action=='upstream':
                z=dict(ids=ids)
                for seed in BANKS[b]:
                    with threadpool_limits(1,user_api='blas'):
                        d,r=pair(net,reduce,x,a['sx'],a['sy'],k,seed)
                    meta['jobs'][f'{t}_{seed}']=r
                    z.update({f'{arm}_{seed}':d[arm] for arm in ARMS})
                    print('upstream',t,seed,flush=True)
                np.savez_compressed(out/f'B{b}_{t}.npz',**z)
                continue
            bank=get_bank(t,b,args.banks_dir)
            name=f'B{b}_{t}.npz'
            meta['bank_files'][name]=sha(args.banks_dir/name)
            for arm in ARMS:
                for s in BANKS[b]:
                    z,r=one(t,b,arm,s,x,ids,bank)
                    name=predname(t,b,arm,s)
                    np.savez_compressed(out/name,**z)
                    meta['jobs'][name]=r
                    print(name,'seconds',round(r['wall'],2),'status',r['meta']['AllScale']['status'],flush=True)
    meta['total_seconds']=time.monotonic()-start
    seal(out,meta)
    print('Sealed',out)
