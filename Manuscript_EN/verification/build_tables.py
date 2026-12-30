"""Recompute the revised numerical tables from archived per-run records. Python 3.10+, standard library.
Use 'python build_tables.py' to verify the supplied CSV files, or pass --out DIR to write a fresh set.
If supplying external records, use the English labels in this archive.
"""
import argparse,csv,statistics as st
from pathlib import Path
from collections import defaultdict

base=Path(__file__).resolve().parent
def read(path,raw=False):
    with path.open('r',encoding='utf-8-sig',newline='') as f:return list((csv.reader if raw else csv.DictReader)(f))
def write(path,rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(rows)
def mean(L,k):return st.fmean(float(x[k]) for x in L)
def total(L,k):return sum(int(x[k]) for x in L)
def pos(n):return f'{n:+d}'.replace('-','−') if n else '0'
def lr(x,y):return f'{x} / {y}'
def build(main,small):
    raw=read(main/'per_start.csv')
    assert len(raw)==4144
    grp=defaultdict(dict)
    for r in raw:
        if not int(r['bank']):continue
        assert abs(float(r['acc'])-100*int(r['correct'])/int(r['N']))<1e-8
        key=(r['task'][:-1],r['head'],r['method'])
        idx=(int(r['bank']),r['task'][-1],int(r['seed']))
        assert idx not in grp[key]
        grp[key][idx]=r
    ds=('cifar','cub');heads=('OmniAdapt','TSNE2')
    anticipated={(b,t,b*1000+s)for b in range(1,6) for t in '23' for s in [0,17,43,71,101]}
    T2=[['Dataset','Branch','KMU','JCR','ΔACC ± SD','Win / tie / loss','Gains / losses','Net']]
    T4=[['Dataset','Branch','Registered','Unregistered','Continuity','Both kept','Both kept + gain']]
    stage=[['Dataset','Branch','Stage','KMU','JCR','ACC_change_pp','Wins','Ties','Losses_ACC','Gains','Losses','Fixed_map_change_pp','Rematching_change_pp','ARI_change','NMI_change']]
    for h,a in zip(heads,('Omni','2D')):
        for d,D in zip(ds,('CIFAR-100','CUB')):
            b=grp[d,h,'KMU'];z=grp[d,h,'AllScale']
            assert set(b)==set(z)==anticipated
            key=sorted(z)
            def stats(keys):
                L=[z[k] for k in keys];B=[b[k] for k in keys]
                dif=[int(u['correct'])-int(v['correct'])for u,v in zip(L,B)]
                assert all(u['N']==v['N'] and u['old']==v['old'] for u,v in zip(L,B))
                return [mean(B,'acc'),mean(L,'acc'),mean(L,'acc')-mean(B,'acc'),sum(v>0 for v in dif),dif.count(0),sum(v<0 for v in dif),total(L,'added'),total(L,'lost')]
            x,y,m,i,j,k,add,lost=stats(key)
            dm=[stats([u for u in key if u[0]==r])[2] for r in range(1,6)]
            assert abs(st.fmean(dm)-m)<1e-9
            T2.append([D,a,f'{x:.3f}',f'{y:.3f}',f'{m:+.3f} ± {st.stdev(dm):.3f}',f'{i} / {j} / {k}',lr(add,lost),pos(add-lost)])
            L=list(z.values())
            reg=total(L,'registered');old=total(L,'old');lr0=total(L,'rlost')
            T4.append([D,a,f'{lr0}/{reg}',f'{lost-lr0}/{old-reg}']+[str(total(L,c)) for c in ('allc','both','plus')])
            for stg in ['2','3','2+3']:
                kk=[u for u in key if u[1] in stg]
                A=[z[u] for u in kk];B=[b[u] for u in kk]
                fix=st.fmean(100*(int(r['fixed'])-int(r['damaged']))/int(r['N']) for r in A)
                rem=st.fmean(100*int(r['rematch'])/int(r['N']) for r in A)
                assert abs(fix+rem-stats(kk)[2])<1e-8
                stage.append([D,a,stg]+list(map(str,stats(kk)+[fix,rem]+[mean(A,v)-mean(B,v) for v in ('ari','nmi')])))
    T3=[['Method']+['CIFAR-100']*3+['CUB-200-2011']*3,['Method']+['ACC','Ret. (%)','Gain/loss']*2]
    for meth,cn in zip(['KMU','Radius','Overlap','BalanceG','CountG','Move3','Joint','Size','AllScale'],['KMU start','No successor rule','Overlap only','Balance','Binary support','3-cluster search','Fixed scale','Own size','JCR']):
        row=[cn]
        for d in ds:
            L=list(grp[d,'OmniAdapt',meth].values());assert len(L)==50
            assert total(L,'lost')+total(L,'kept')==total(L,'old')
            row.extend([f"{mean(L,'acc'):.3f}",f"{100*total(L,'kept')/total(L,'old'):.2f}",lr(total(L,'added'),total(L,'lost'))] if meth!='KMU' else [f"{mean(L,'acc'):.3f}",'—','—'])
        T3.append(row)
    T5=[['Freq.','Method']+['Caltech-101']*4+['Flowers-102']*4,['Freq.','Method']+['ACC','Retained','Rare','New']*2]
    S12=[['Freq.','Method']+['Caltech-101']*3+['Flowers-102']*3,['Freq.','Method']+['ARI','NMI','Gain/loss']*2]
    starts=read(small/'starts.csv')
    events=read(small/'class_events.csv')
    for cond,f in zip(('Natural','Stress'),('Nat.','Sub.')):
        for method,m in zip(('KMU','Joint','Size','AllScale'),('KMU','Fixed scale','Own size','All active')):
            r=[f,m];u=[f,m]
            for d in ('Cal','Flo'):
                match=lambda q:q['arm']=='OmniAdapt' and q['condition']==cond and q['dataset']==d
                X=[q for q in starts if match(q) and q['method']==method]
                assert len(X)==(20 if cond=='Natural' else 40)
                E=[q for q in events if match(q)]
                v='old' if method=='KMU' else method
                cnt=lambda flag:sum(int(q[v]) for q in E if flag(q))
                assert cnt(lambda q:int(q['small_rep']))==total(X,'small_kept')
                assert cnt(lambda q:int(q['target']))==total(X,'target_covered')
                assert cnt(lambda q:int(q['target']) and not int(q['old']))==total(X,'target_added')
                assert total(X,'target_added')+total(X,'target_old_kept')==total(X,'target_covered')
                assert cnt(lambda q:not int(q['old']))==total(X,'added') and total(E,'old')-cnt(lambda q:int(q['old']))==total(X,'lost')
                r.extend([f"{mean(X,'acc'):.3f}",f"{total(X,'small_kept')}/{total(X,'exposed')}",f"{total(X,'target_covered')}/{total(X,'target')}",str(total(X,'target_added')) if method!='KMU' else '—'])
                u.extend([f"{mean(X,'ari'):.4f}",f"{mean(X,'nmi'):.4f}",lr(total(X,'added'),total(X,'lost')) if method!='KMU' else '—'])
            T5.append(r);S12.append(u)
    return dict(T2=T2,T3=T3,T4=T4,T5=T5,S12=S12,paired_stages=stage)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay',type=Path);parser.add_argument('--out',type=Path);p=parser.parse_args()
    root=p.replay or base
    outs=build(root/'audit',root/'KSmall01/results')
    prior=root/'reconstructed'
    for n in ['T1','T1_index','T6']+['S'+str(i) for i in range(1,12)]:
        data=read(prior/(n+'.csv'),True)
        if n=='T6':
            data[0]=['Test']+['Recovery cost (394 targets)']*3+['Budget boundary (10 targets)']*3
            data[1]=['Test','Under','Equal','Open','Both','Full only','Open']
            assert all(sum(map(int,q[1:4]))==394 and sum(map(int,q[4:7]))==10 for q in data[2:])
        outs[n]=data
    for n,t in outs.items():
        f=n+'.csv'
        if p.out:write(p.out/f,t)
        else:assert t==read(base/'tables'/f,True),n
    print('PASS: paired results and ablation counts, small-class records, boundary totals, and archived tables,',len(outs),'files.')
