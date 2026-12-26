"""Python 3.10+. Regenerate all displayed performance rows from archived runs.
No training, fitting, initialization choice for prediction or new model runs.
"""
from pathlib import Path
from statistics import fmean
import csv,sys,math
from collections import defaultdict
base=Path(__file__).resolve().parent
def read(p):
    with p.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def matrix(p):
    with p.open(encoding='utf-8-sig',newline='')as f:return list(csv.reader(f))
def mean(L,k):return fmean(float(r[k])for r in L)
def total(L,k):return sum(int(r[k])for r in L)
def close(a,b):assert abs(float(a)-float(b))<1e-8,(a,b)
def fmt(x):return f'{float(x):.3f}'
def signed(x):return f'{x:+d}'.replace('-','−')if x else '0'
def row(q,keys):return {k:q[k]for k in keys}
dslist=('cifar','cub')
arms=('OmniAdapt','TSNE2')
D={'cifar':'CIFAR-100','cub':'CUB'}
A={'OmniAdapt':'Omni','TSNE2':'二维'}
M={'P':'单次划分','Warm':'回收前','KMU':'中心回收（KMU）','ImageLloyd':'图像欧氏 Lloyd','ImageSphere':'图像球面 Lloyd','CellLloyd':'单元欧氏 Lloyd','CellSphere':'单元球面 Lloyd','CellKMU':'单元中心回收','CellWardSplit':'单元 Ward 拆并','CellMSC':'两簇合并再划分','Radius':'取消后继约束','Overlap':'仅成员重叠','BalanceG':'均衡目标','CountG':'二值支持计数','Move3':'三簇局部搜索','Joint':'固定尺度','Size':'小簇自身尺度','AllScale':'联合重组（本文）'}
direct={'kmeans':'K-Means++','mini':'小批量 K-Means','spectral':'谱聚类','ward':'Ward 层次聚类'}
abl=('Radius','Overlap','BalanceG','CountG','Move3','Joint','Size','AllScale')
def build(path):
    raw=read(path/'per_start.csv')
    old=read(path/'per_bank.csv')
    pre=read(path/'replay_by_start.csv')
    assert len(raw)==4144 and len(old)==408 and len(pre)==240
    key=lambda r:(r['task'],r['head'],int(r['bank']),int(r['seed']))
    prior={(key(r),r['method']):r for r in raw}
    assert len(prior)==len(raw)
    for r in pre:
        for m in ('P','KMU','AllScale'):
            z=prior[key(r),m]
            assert z['N']==r['N'] and z['correct']==r[m+'_hits']
        raw.append(dict(row(r,['task','head','bank','seed','N']),method='Warm',correct=r['Warm_hits'],acc=r['Warm_pct'],ari=r['Warm_ari'],nmi=r['Warm_nmi'],split=r['Warm_split'],merge=r['Warm_merge']))
    data=defaultdict(list);groups={};winners=[];best={};s9=[['方法','种子']+['CIFAR-100']*3+['CUB-200-2011']*3,['方法','种子']+['ACC','ARI','NMI']*2]
    ref={(r['dataset'],r['head'],r['method'],int(r['bank'])):r for r in old}
    for r in raw:
        t,a,g,s=key(r);m=r['method'];ds=t[:-1]
        assert int(r['N'])==dict(cifar2=10538,cifar3=9675,cub2=1719,cub3=1819)[t]
        close(100*int(r['correct'])/int(r['N']),r['acc'])
        if m in direct:
            assert not g
            data[ds,'direct',m,s].append(r)
        else:data[ds,a,m,g].append(r)
    for kk,L in data.items():
        ds,a,m,g=kk
        for j in ('2','3'):
            assert sorted(int(r['seed'])for r in L if r['task']==ds+j)==([g]if a=='direct'else[g*1000+i for i in (0,17,43,71,101)])
        t=dict(dataset=ds,head=a,method=m,group_or_seed=g)
        t.update({k:mean(L,k) for k in ('acc','ari','nmi','split','merge')})
        if a!='direct' and m!='Warm':
            x=ref[kk]
            t.update({k:total(L,k) for k in ('old','kept','added','lost','fixed','damaged','rematch')})
            assert t['kept']+t['lost']==t['old']
            t['retained_pct']=100*t['kept']/t['old']
            for k in ('acc','ari','nmi','split','merge','old','added','lost','kept','retained_pct','fixed','damaged','rematch'):close(t[k],x[k])
        groups[kk]=t
    assert len(groups)==464
    for ds in dslist:
        for a in (*arms,'direct'):
            for m in (M if a!='direct' else direct):
                seeds=range(1,6) if a!='direct'else ([0] if m=='ward' else [0,17,43,71,101])
                x=max((groups[ds,a,m,b]for b in seeds),key=lambda z:(z['acc'],-z['group_or_seed']))
                best[ds,a,m]=x;winners.append(x)
    assert len(winners)==80
    def score(x):return [fmt(x['acc']),f"{x['ari']:.4f}",f"{x['nmi']:.4f}"]
    def pair(m,a,label):
        r=[label]
        for ds in dslist:
            x=best[ds,a,m]
            sub=[v for (dt,hd,mth,bk),v in groups.items() if (dt,hd,mth)==(ds,a,m) and (a=='direct' or bk in range(1,6))]
            lo=min(sub,key=lambda v:(v['acc'],v['group_or_seed']))
            def endpoint(z):
                name='s' if a=='direct' else 'B'
                return fmt(z['acc'])+' ('+name+str(z['group_or_seed'])+')'
            r+=([endpoint(lo),endpoint(x)] if m!='ward' else ['—',fmt(x['acc'])])+score(x)[1:]
        return r
    t1=[['方法']+['CIFAR-100']*4+['CUB-200-2011']*4,['方法']+['最低 ACC','最高 ACC','ARI','NMI']*2]
    for m,label in direct.items():
        t1.append(pair(m,'direct',label))
        for s in ([0]if m=='ward'else [0,17,43,71,101]):
            s9.append([label,'—'if m=='ward'else str(s)]+sum((score(groups[ds,'direct',m,s]) for ds in dslist),[]))
    for a,name in [('TSNE2','二维'),('OmniAdapt','Omni')]:
        for m in ('P','Warm','KMU','AllScale')if a=='TSNE2'else [*list(M)[:10],'AllScale']:
            label=name+' · '+{'P':'单次划分','Warm':'回收前','KMU':'KMU','AllScale':'联合重组'}.get(m,'') if m in ('P','Warm','KMU','AllScale')else M[m]
            t1.append(pair(m,a,label))
    t2=[['数据集','分支','组别','阶段','ACC','同类错拆','异类错合','原有','新增 / 丢失']]
    for a in arms:
        for ds in dslist:
            b=best[ds,a,'AllScale']['group_or_seed']
            assert b==(2 if ds=='cifar'else 3)
            L=data[ds,a,'AllScale',b]
            for st in '23':
                z=[r for r in L if r['task']==ds+st]
                t2.append([D[ds],A[a],f'B{b}',f'S{st}',fmt(mean(z,'acc')),f"{mean(z,'split'):,.1f}",f"{mean(z,'merge'):,.1f}",str(total(z,'old')),f"{total(z,'added')} / {total(z,'lost')}"])
    t3=[['方法']+['CIFAR-100']*4+['CUB-200-2011']*4,['方法']+['组别','ACC','保留率','新增/丢失']*2]
    t4=[['对照方法']+['CIFAR-100']*3+['CUB-200-2011']*3,['对照方法']+['保留差','新增差','覆盖差']*2]
    for m in abl:
        r=[M[m]];p=[M[m]]
        for ds in dslist:
            x=best[ds,'OmniAdapt',m]
            r.extend([f"B{x['group_or_seed']}",fmt(x['acc']),f"{x['retained_pct']:.2f}",f"{x['added']} / {x['lost']}"])
            def sum5(m,k):return sum(groups[ds,'OmniAdapt',m,j][k]for j in range(1,6))
            assert sum5('AllScale','old')==sum5(m,'old')
            kept=sum5('AllScale','kept')-sum5(m,'kept')
            added=sum5('AllScale','added')-sum5(m,'added')
            p.extend([signed(kept),signed(added),signed(kept+added)])
        t3.append(r)
        if m!='AllScale':t4.append(p)
    scale=read(path/'summary.csv')
    t6=[['频数','方法']+['Caltech-101']*3+['Flowers-102']*3,['频数','方法']+['小簇保留','稀缺覆盖','新增/丢失']*2]
    for c,cl in [('Natural','自然'),('Stress','缩减')]:
        for m,n in [('KMU','中心回收'),('Joint','固定尺度'),('Size','自身尺度'),('AllScale','全部有效尺度')]:
            r=[cl,n]
            for ds in ('Cal','Flo'):
                x,=[v for v in scale if v['dataset']==ds and v['condition']==c and v['method']==m and v['arm']=='OmniAdapt']
                r.extend([x['small_kept']+'/'+x['exposed'],x['target_covered']+'/'+x['target'],x['added']+' / '+x['lost']])
            t6.append(r)
    out=dict(T1=t1,T2=t2,T3=t3,T4=t4,T6=t6,S9=s9)
    for no,a in enumerate(arms,10):
        lines=[['方法']+['CIFAR-100']*5+['CUB-200-2011']*5,['方法']+['B1','B2','B3','B4','B5']*2]
        for m in M:
            lines.append([M[m]]+[fmt(groups[ds,a,m,j]['acc'])for ds in dslist for j in range(1,6)])
        out['S'+str(no)]=lines
    def full(L):
        names=['dataset','head','method','group_or_seed','acc','ari','nmi','split','merge','old','kept','added','lost','retained_pct','fixed','damaged','rematch']
        return [names]+[[str(x.get(k,''))for k in names]for x in L]
    out['all_groups']=full(sorted(groups.values(),key=lambda r:tuple(r[k] for k in ('head','dataset','method','group_or_seed'))))
    out['selected']=full(winners)

    # Archived peak and range summaries remain separate from paired effects.
    for i in [1,2,3]:
        out['extended/T'+str(i)]=out['T'+str(i)]
    out['extended/T4']=out['T4']
    out['T5']=out.pop('T6')
    t1=[['方法','CIFAR-100 ACC','CUB ACC']]
    trace=[['方法','数据集','来源','种子或重建编号','ACC','同次中心回收','同次联合重组']]
    for a,m,name,b,c in [('direct','kmeans','K-Means++',0,0),('direct','spectral','谱聚类',71,71),
            ('TSNE2','KMU','二维聚类＋中心回收',3,1),('TSNE2','AllScale','二维聚类＋联合重组',1,3),
            ('OmniAdapt','P','OmniGCD 单次划分',2,2),('OmniAdapt','KMU','OmniGCD＋中心回收',1,4),
            ('OmniAdapt','AllScale','OmniGCD＋联合重组',2,3)]:
        z=[name]
        for ds,idx in zip(dslist,(b,c)):
            v=groups[ds,a,m,idx]['acc']
            z.append(fmt(v)+'%')
            trace.append([name,D[ds],'种子' if a=='direct' else '重建',str(idx),str(v)]+([str(groups[ds,a,m0,idx]['acc']) for m0 in ['KMU','AllScale']] if a!='direct' else ['','']))
        t1.append(z)
    out['T1']=t1
    out['T1_index']=trace
    def L5(ds,a,m):
        return [r for i in range(1,6) for r in data[ds,a,m,i]]
    def count(L,k):return sum(int(i[k]) for i in L)
    t2=[['数据集','分支','单次','回收前','中心回收','联合重组','胜 / 平 / 负','新增 / 丢失']]
    t4=[['数据集','上游','已登记丢失','未登记丢失','全簇延续','双重保留','兼增覆盖']]
    for a in arms:
        for ds in dslist:
            L=L5(ds,a,'AllScale');P=L5(ds,a,'KMU')
            assert len(L)==len(P)==50 and list(map(key,L))==list(map(key,P))
            diff=[int(r['correct'])-int(s['correct']) for r,s in zip(L,P)]
            win=' / '.join(str(n) for n in (sum(d>0 for d in diff),diff.count(0),sum(d<0 for d in diff)))
            t2.append([D[ds],A[a]]+[fmt(mean(L5(ds,a,m),'acc'))for m in ('P','Warm','KMU','AllScale')]+[win,f"{count(L,'added')} / {count(L,'lost')}"])
            lost,reg,rlost,o=[count(L,k) for k in ['lost','registered','rlost','old']]
            t4.append([D[ds],A[a],f'{rlost}/{reg}',f'{lost-rlost}/{o-reg}']+[str(count(L,k)) for k in ['allc','both','plus']])
    out['T2']=t2;out['T4']=t4
    t3=[['方法']+['CIFAR-100']*3+['CUB-200-2011']*3,['方法']+['ACC','保留率','新增/丢失']*2]
    for m in abl:
        z=[M[m]]
        for ds in dslist:
            L=L5(ds,'OmniAdapt',m)
            assert len(L)==50
            z+=[fmt(mean(L,'acc')),f"{100*count(L,'kept')/count(L,'old'):.2f}",f"{count(L,'added')} / {count(L,'lost')}"]
        t3.append(z)
    out['T3']=t3
    # Table 6 is transcribed from the previously certified external cost table.
    return out
if __name__=='__main__':
    raise SystemExit('Run python -B reproduce.py quick or replay from the repository root.')
