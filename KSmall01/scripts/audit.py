"""Independent per-instance set checks, including all prefix guards, pair errors and class retention."""
from predict import R,sha
from score import O,write
import numpy as np,json,csv,collections
from sklearn.metrics.cluster import pair_confusion_matrix
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
def verify():
    frozen=json.loads((R/'checks/frozen.json').read_text())
    for name,h in frozen.items():assert sha(R/name)==h
    with (O/'starts.csv').open(encoding='utf-8-sig')as f:
        idx={(a['pool'],a['arm'],a['seed'],a['method']):a for a in csv.DictReader(f)}
    assert len(idx)==960
    out=[]
    for path in sorted((R/'pred').glob('*.npz')):
        l=json.loads(path.with_suffix('.json').read_text())
        name=path.stem.rsplit('_',2)[0]
        with np.load(path)as f,np.load(R/'holdout'/f'{name}.npz')as tr,np.load(R/'input'/f'{name}.npz')as u:
            y=tr['y'];k=int(u['k']);n=len(y);X=u['x'];old=f['KMU'];base=f['base'];ix=f['inv']
            C=f['C'].astype(int);A=C[ix];M=l['scale'];w=f['w'];sizes=A.sum(0)
            assert np.array_equal(tr['ids'],u['ids']) and np.array_equal(f['ids'],tr['ids'])
            assert np.array_equal(A[:,base].argmax(1),old)
            assert np.array_equal(np.bincount(ix),w)
            assert np.all(A[:,base].sum(1)==1)
            assert M==(2*n+k)//(2*k)
            tiny=np.flatnonzero(2*sizes[base]<=M)
            assert {q['position']for q in l['blind']}==set(tiny)
            cell=np.zeros((len(w),X.shape[1]))
            np.add.at(cell,ix,X)
            for info in l['blind']:
                j=info['position'];members=old==j;s=int(members.sum())
                cand=np.flatnonzero(2*A[members].sum(0)>np.maximum(s,sizes))
                cells=np.flatnonzero(C[:,base[j]])
                # Row-by-row counts are independent of prefix.build_rows, including membership.
                ranks=np.argsort(-(cell[cells]@X.T),kind='stable')[:,:2*s-1]
                allowed={}
                for t in range(s//2+1,2*s):
                    ok=2*members[ranks[:,:t]].sum(1)>max(s,t)
                    if 2*sum(w[cells][ok])<=s:continue
                    win=set()
                    for c in cand:
                        enough=2*A[ranks[:,:t],c].sum(1)>max(sizes[c],t)
                        if 2*sum(w[cells][ok&enough&(C[cells,c]>0)])>max(s,sizes[c]):win.add(c)
                    allowed[t]=win
                assert list(allowed)==info['scales']
                assert info['Size']==(sorted(allowed[s]) if s in allowed else None)
                assert info['AllScale']==(sorted(set.intersection(*allowed.values())) if allowed else None)
            prev=None
            for m in ('KMU','Joint','Size','AllScale'):
                p=f[m].astype(int)
                tt=np.zeros((k,k),int);np.add.at(tt,(y,p),1)
                represented={i for i,z in enumerate(tt) if any(2*z>np.maximum(sum(z),tt.sum(0)))}
                if m=='KMU':
                    original=represented
                    exposed={i for i in original if tt[i].argmax()in tiny}
                r=idx[name,l['arm'],str(l['seed']),m]
                assert len(exposed)==int(r['exposed'])and len(exposed&represented)==int(r['small_kept'])
                assert len(original&represented)==int(r['kept'])
                assert len(represented-original)==int(r['added'])
                assert int(r['hits'])==tt[linear_sum_assignment(tt,maximize=True)].sum()
                pc=pair_confusion_matrix(y,p)
                assert pc[0,1]==2*int(r['merge']) and pc[1,0]==2*int(r['split'])
                if m=='KMU':continue
                H=f['H_'+m];sel=f['sel_'+m]
                assert np.all(A[:,sel].sum(1)==1) and np.all(H[:,sel].sum(1)==1)and len(sel)==k
                assert np.all(H[:,base].sum(1)==1)
                if prev is not None:
                    assert np.all(prev[:,sel].sum(1)==1)
                prev=H
            out.append(dict(pool=name,arm=l['arm'],seed=l['seed'],small=len(tiny),certificate='PASS'))
    assert len(out)==240
    write('audit',out)
    print('Independent recheck PASS',len(out),'small cluster events',sum(x['small']for x in out))
if __name__=='__main__':
    with threadpool_limits(1):verify()
