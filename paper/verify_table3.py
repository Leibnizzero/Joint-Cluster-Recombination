"""Verify archived totals and create the paper's ablation tables. Python >=3.10, stdlib only."""
import argparse,csv,statistics
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--folder',type=Path,default=Path(__file__).resolve().parent)
p.add_argument('--out',type=Path,default=Path('checked_tables'))
p.add_argument('--historical',type=Path,help='Optional path to the validation export per_start.csv')
args=p.parse_args()
assert __debug__
base=args.folder; out=args.out
out.mkdir(exist_ok=True,parents=True)
def read(f):
    with f.open(encoding='utf-8-sig',newline='')as h:return list(csv.DictReader(h))
def write(f,a):
    with (out/f).open('w',encoding='utf-8-sig',newline='')as h:csv.writer(h).writerows(a)
    if (base/f).exists() and base.resolve()!=out.resolve():
        assert (out/f).read_bytes()==(base/f).read_bytes(),f
b=read(base/'by_start.csv');g=read(base/'groups.csv')
def ids(x):return set(x.split('|'))-{''}
def key(r):return (r['task'],r['bank'],r['head'],r['seed'],r['method'])
idx={key(r):r for r in b}
assert len(idx)==len(b)==2160
if args.historical:
    ref={key(r):r for r in read(args.historical)}
    for k,r in idx.items():
        z=ref[k]
        for c in 'correct N old kept lost added merge split equiv equal_full'.split():
            assert int(z[c])==int(r[c]),(k,c)
        assert abs(float(z['acc'])-float(r['acc']))<1e-10
        if r['method']=='AllScale':
            for c in ('allc','both','plus'):assert z[c]==r[c]
    print('Verified saved validation scores for 2160 outputs.')
for k,r in idx.items():
    z=idx[k[:-1]+('AllScale',)]
    assert r['old_ids']==z['old_ids'] and r['N']==z['N']
    a,l,orig=map(lambda c:ids(r[c+'_ids']),('added','lost','old'))
    assert l<=orig and not a&orig
    assert (len(a),len(l),len(orig))==tuple(int(r[c])for c in ('added','lost','old'))
    f=ids(z['lost_ids'])
    assert (len(l-f),len(f-l),len(f&l))==tuple(int(r[c])for c in ('saved_by_full','lost_only_full','lost_both'))
    assert ids(r['small_old_ids'])&l==ids(r['small_lost_ids'])
methods={'KMU':'中心回收起点','Radius':'取消后继约束','Overlap':'仅成员重叠','BalanceG':'均衡目标','CountG':'二值支持计数',
         'Move3':'三簇局部搜索','Joint':'固定尺度','Size':'小簇自身尺度','AllScale':'联合重组（本文）'}
dslist=['cifar','cub']
def subset(ds,m,h='OmniAdapt',grp='B0'):
    return [r for r in b if r['dataset']==ds and r['method']==m and r['head']==h and (r['bank']=='0')==(grp=='B0')]
def group(ds,m,h='OmniAdapt',grp='B0'):
    return next(i for i in g if (i['dataset'],i['method'],i['head'],i['group'])==(ds,m,h,grp))
for rec in g:
    data=subset(rec['dataset'],rec['method'],rec['head'],rec['group'])
    assert len(data)==int(rec['starts'])==(10 if rec['group']=='B0'else 50)
    assert len({r['task'] for r in data})==2
    assert sum(r['task'].endswith('2') for r in data)==len(data)//2
    for c in list(rec)[5:]:
        if c=='retention':v=100*int(rec['kept'])/int(rec['old'])
        elif c=='acc':v=statistics.mean(100*int(r['correct'])/int(r['N']) for r in data)
        elif c in ('split','merge'):v=statistics.mean(int(r[c])for r in data)
        else:v=sum(int(r[c]) for r in data)
        assert abs(v-float(rec[c]))<1e-10
t=[['方法']+['CIFAR-100']*5+['CUB-200-2011']*5,['方法']+['ACC','保留率','新增/丢失','错拆','错合']*2]
for m,label in methods.items():
    if m=='Size':continue
    row=[label]
    for ds in dslist:
        r=group(ds,m)
        row.extend([f"{float(r['acc']):.3f}",f"{float(r['retention']):.2f}",f"{r['added']} / {r['lost']}",f"{float(r['split']):,.1f}",f"{float(r['merge']):,.1f}"])
    t.append(row)
write('T3.csv',t)
s1=[['对照方法']+['CIFAR-100']*4+['CUB-200-2011']*4,['对照方法']+['仅对照丢失','仅本文丢失','均丢失','新增数']*2]
for m,label in methods.items():
    if m in ('KMU','AllScale'):continue
    row=[label]
    for ds in dslist:
        r=group(ds,m,grp='B1-B5')
        f=group(ds,'AllScale',grp='B1-B5')
        row.extend([r['saved_by_full'],r['lost_only_full'],r['lost_both'],r['added']+' / '+f['added']])
    s1.append(row)
write('S1.csv',s1)
s2=[['分支','邻域尺度','有后继的小簇','原有代表保留','全部丢失','全部新增','同分区']]
for h,hl in [('OmniAdapt','Omni'),('TSNE2','二维')]:
    for m,ml in [('Joint','固定'),('Size','小簇自身'),('AllScale','全部有效')]:
        r=group('cub',m,h,'B1-B5')
        f=lambda a,b:f"{int(r[a])-int(r[b])} / {r[a]}"
        s2.append([hl,ml,f('small','small_orphans'),f('small_old','small_lost'),r['lost'],r['added'],r['equiv']+' / 50' if m!='AllScale'else '—'])
write('S2.csv',s2)
s3=[['分支','数据集','对照方法','本文ACC提高/相同/降低','两类错误均减少','两类错误均增加','新类同分区','全池同分区']]
for h,hl in [('OmniAdapt','Omni'),('TSNE2','二维')]:
    for ds,dl in [('cifar','CIFAR-100'),('cub','CUB')]:
        for m,ml in methods.items():
            if m=='AllScale':continue
            z=subset(ds,m,h,'B1-B5')
            pairs=[(r,idx[key(r)[:-1]+('AllScale',)])for r in z]
            vals=[int(r['correct'])-int(v['correct'])for v,r in pairs]
            wins=[sum((q>0)-(q<0)==d for q in vals)for d in (1,0,-1)]
            cnt=lambda d:sum(all(d*(int(r[c])-int(v[c]))>0 for c in ('split','merge')) for v,r in pairs)
            s3.append([hl,dl,ml,' / '.join(map(str,wins)),cnt(-1),cnt(1),sum(int(r['equiv'])for r in z),sum(int(r['equal_full'])for r in z)])
write('S3.csv',s3)
print('T3, S1, S2 and S3 verified. No clustering run.')
