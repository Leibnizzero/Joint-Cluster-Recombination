"""Read-only re-evaluation of sealed predictions, with identical starts paired.
Run with Python 3.12, numpy and scipy. No fitting or model selection.
"""
import argparse, csv, hashlib, json, statistics
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
arg=argparse.ArgumentParser()
arg.add_argument('repo',type=Path,help='Path to Semantic-Recoverability')
arg.add_argument('--out',type=Path,default=Path('rechecked'))
args=arg.parse_args()
root=args.repo
out=args.out
out.mkdir(exist_ok=True,parents=True)
manifest=json.loads((root/'manifest.json').read_text('utf8'))
def check(s):
    p=root/s
    assert hashlib.sha256(p.read_bytes()).hexdigest()==manifest[s],s
    return p
def load(s):
    with np.load(check('data/'+s+'.npz'),allow_pickle=False)as f:
        return dict(f)
def write(name,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        if isinstance(rows[0],dict):
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
        else:w=csv.writer(f)
        w.writerows(rows)
def canon(v):
    _,order,idx=np.unique(v,return_index=True,return_inverse=True)
    return np.argsort(np.argsort(order))[idx.reshape(-1)]
def majority(A):
    return (2*A>np.maximum(A.sum(1)[:,None],A.sum(0))).any(1)
def pairs(a):return int(np.sum(a*(a-1)//2))
def index(se):return '|'.join(str(x)for x in sorted(se))
def where(b):return set(map(int,np.flatnonzero(b)))
cfg=json.loads(check('configs/protocol.json').read_text())
names={'KMU':'中心回收起点','Radius':'取消后继约束','Overlap':'仅要求成员重叠',
       'BalanceG':'均衡目标','CountG':'二值支持计数','Move3':'三簇局部搜索',
       'Joint':'固定尺度','Size':'仅用小簇自身尺度','AllScale':'多簇联合重组（本文）'}
rows=[]; groups=[]
for task in cfg['stages']:
    ds=cfg['tasks'][task]['dataset']
    k=cfg['tasks'][task]['k']
    labels=load('evaluation/'+task)
    ids=load('splits/'+task)['ids']
    assert hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()==cfg['tasks'][task]['id_hash']
    assert np.array_equal(labels['ids'],ids) and len(np.unique(ids))==len(ids)
    y=labels['y'].astype('i8')
    assert y.min()==0 and y.max()<=k
    valid=y<k
    n=len(y)
    m=(2*n+k)//(2*k)
    def cross(a,b):
        return np.bincount(a*k+b,minlength=(k+1)*k).reshape(k+1,k)
    for bank,starts in enumerate(cfg['banks']):
        for head in cfg['arms']:
            for seed in starts:
                z=load('predictions/B%d_%s_%s_%d'%(bank,task,head,seed))
                assert np.array_equal(z['ids'],ids)
                p=z['KMU'].astype('i8'); full=z['AllScale']
                base=z['base']; C=z['C']; H=z['H']; w=z['w']; inv=z['inv']
                assert np.array_equal(p,C[:,base].argmax(1)[inv])
                assert np.array_equal(np.bincount(inv),w)
                t0=cross(y,p)
                rep0=where(majority(t0)[:k])
                size=t0.sum(0)
                small=2*size<=m
                reg=H[:,base].sum(0).astype(bool)
                def orig(mask):
                    return where((2*t0[:k,mask]>np.maximum(t0.sum(1)[:k,None],size[mask])).any(1))
                smallrep=orig(small); rights=orig(reg)
                meta=dict(dataset=ds,task=task,bank=bank,head=head,seed=seed)
                per={}
                for method in names:
                    u=z[method].astype('i8')
                    sel=base if method=='KMU' else z['sel_'+method]
                    assert len(sel)==k and (C[:,sel].sum(1)==1).all()
                    assert np.array_equal(canon(C[:,sel].argmax(1)[inv]),canon(u))
                    assert np.unique(u).tolist()==list(range(k))
                    if method in ('AllScale','KMU','Move3','CountG','BalanceG'):
                        assert (H[:,sel].sum(1)==1).all()
                    T=cross(y,u); F=T[:k]; ij=linear_sum_assignment(-F)
                    hits=int(F[ij].sum()); num=int(valid.sum())
                    rep=where(majority(T)[:k]); added=rep-rep0; lost=rep0-rep
                    cont=majority(cross(p,u)[:k])
                    good=cont.all() and not lost
                    gain=not lost and bool(added)
                    eq=np.array_equal(canon(full[valid]),canon(u[valid]))
                    eqall=np.array_equal(canon(full),canon(u))
                    split=pairs(F.sum(1))-pairs(F); merge=pairs(F.sum(0))-pairs(F)
                    rr=dict(**meta,method=method,N=num,correct=hits,acc=100*hits/num,
                        old=len(rep0),kept=len(rep0&rep),lost=len(lost),added=len(added),
                        split=split,merge=merge,equiv=int(eq),equal_full=int(eqall),
                        no_loss=int(not lost),gain_no_loss=int(gain),allc=int(cont.all()),
                        both=int(good),plus=int(good and gain),orphans=int((~cont).sum()),
                        small=int(small.sum()),small_registered=int((small&reg).sum()),
                        small_orphans=int((small&~cont).sum()),small_old=len(smallrep),
                        small_lost=len(smallrep&lost),reg_old=len(rights),reg_lost=len(rights&lost),
                        missed_support=int((H[:,sel].sum(1)==0).sum()),
                        cost_score=int(z['cost'][sel].sum())//(n+1),
                        old_ids=index(rep0),added_ids=index(added),lost_ids=index(lost),
                        small_old_ids=index(smallrep),small_lost_ids=index(smallrep&lost),
                        small_reg_old_ids=index(smallrep&rights),reg_old_ids=index(rights))
                    per[method]=(rr,lost,added)
                for method,(rr,lost,added) in per.items():
                    ref,fl,fa=per['AllScale']
                    rr.update(saved_by_full=len(lost-fl),lost_only_full=len(fl-lost),lost_both=len(fl&lost),
                              new_only_full=len(fa-added),new_only_variant=len(added-fa),new_both=len(fa&added),
                              full_minus_variant_hits=ref['correct']-rr['correct'])
                    assert rr['saved_by_full']-rr['lost_only_full']==len(lost)-len(fl)
                    rows.append(rr)
assert len(rows)==240*len(names)
write('by_start.csv',rows)
for ds in ('cifar','cub'):
    for head in cfg['arms']:
        for group in ('B0','B1-B5'):
            for method in names:
                a=[r for r in rows if r['dataset']==ds and r['head']==head and r['method']==method and (r['bank']==0)==(group=='B0')]
                assert len(a)==(10 if group=='B0'else 50)
                total=lambda key:sum(u[key] for u in a)
                avg=lambda key:statistics.mean(u[key] for u in a)
                keys='old kept lost added equiv equal_full no_loss gain_no_loss allc both plus orphans small small_registered small_orphans small_old small_lost reg_old reg_lost missed_support saved_by_full lost_only_full lost_both new_only_full new_only_variant new_both'.split()
                groups.append(dict(dataset=ds,head=head,group=group,method=method,starts=len(a),
                     acc=avg('acc'),retention=100*total('kept')/total('old'),
                     split=avg('split'),merge=avg('merge'),**{key:total(key) for key in keys}))
write('groups.csv',groups)
base={(u['dataset'],u['method']):u for u in groups if u['head']=='OmniAdapt'and u['group']=='B0'}
original=list(csv.reader(check('reference/T3.csv').open(encoding='utf-8-sig')))
for method,old in zip([s for s in names if s not in ('KMU','Size')],original[2:],strict=True):
    for ds,j in [('cifar',1),('cub',5)]:
        r=base[ds,method]
        assert old[j:j+4]==[f"{r['acc']:.3f}",f"{r['retention']:.2f}",f"{r['added']} / {r['lost']}",str(r['equiv']) if method!='AllScale'else '—']
print('Verified %d input packs, %d scored outputs, original table 3 reproduced.'%(len(rows)//len(names),len(rows)))
