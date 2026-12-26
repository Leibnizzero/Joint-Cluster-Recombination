"""Additional numerical cross-checks for the supplements. Run via reproduce.py replay."""
from pathlib import Path
import csv, subprocess, sys
from statistics import fmean, stdev
from check_results import read, matrix

root = Path(__file__).resolve().parent.parent
audit = root/'audit'
supp = root/'tables'
out = root/'reconstructed'
small = root/'KSmall01/results'
core = root/'Semantic-Recoverability'
def check(name, cells, left, top):
    fixture = matrix(supp/(name+'.csv'))
    body = [r[left:] for r in fixture[top:]]
    assert len(body)==len(cells),name
    for i,(ref,row) in enumerate(zip(body,cells)):
        assert ref==row,(name,i,ref,row)
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        csv.writer(f).writerows(fixture[:top]+[r[:left]+v for r,v in zip(fixture[top:],cells)])
    print('Numeric cells verified:',name,flush=True)

def run(name,*args):
    subprocess.run([sys.executable,'-B','-X','utf8',root/'paper'/name,*args],cwd=root,check=True)

detail = root/'paired_counts'
run('recheck_ablation.py',core,'--out',detail)
run('verify_table3.py','--folder',detail,'--out',detail,'--historical',audit/'per_start.csv')
for name,src,left,top in [('S1','S1',1,2),('S2','S2',2,1),('S3','S3',3,1),('S8','T3',1,2)]:
    check(name,[r[left:] for r in matrix(detail/(src+'.csv'))[top:]],left,top)

def signed(x,precision=3):
    return (('+' if x>0 else '')+f'{x:.{precision}f}').replace('-','−')
arms=('OmniAdapt','TSNE2')
datasets=('cifar','cub')
s4=[]
effects=read(small/'effects.csv')
for arm in arms:
    for ds in ('Cal','Flo'):
        for mode in ('Natural','Stress'):
            for ref in ('Joint','Size'):
                x,=[r for r in effects if (r['arm'],r['dataset'],r['condition'],r['baseline'])==(arm,ds,mode,ref) and r['variant']==('Size' if ref=='Joint' else 'AllScale')]
                s4.append([x['exposed_classes'],'固定→自身' if ref=='Joint' else '自身→全部',
                           x['saved']+'/'+x['harmed'],signed(float(x['macro_delta_pp']),2),
                           x['positive_panels']+'/'+x['negative_panels'],
                           str(int(x['rotations'])-int(x['same']))+'/'+x['rotations'],signed(float(x['acc_delta_pp']))])
check('S4',s4,2,1)

raw=read(audit/'per_start.csv')
for r in read(audit/'replay_by_start.csv'):
    raw.append(dict(r,method='Warm',acc=r['Warm_pct'],ari=r['Warm_ari'],nmi=r['Warm_nmi'],
                    split=r['Warm_split'],merge=r['Warm_merge']))
def get(ds,arm,m,b=0,stage=''):
    sub=[r for r in raw if r['task'].startswith(ds) and r['task'].endswith(stage)
         and r['head']==arm and int(r['bank'])==b and r['method']==m]
    assert len(sub)==(5 if stage else 10),(ds,arm,m,b,stage)
    return sub
def mean(rs,k='acc'):
    return fmean(float(r[k]) for r in rs)
s5=[]
for arm in arms:
    for ds in datasets:
        for i in range(1,6):
            p,w,k,j=[get(ds,arm,m,i) for m in ('P','Warm','KMU','AllScale')]
            s5.append([str(i),f'{mean(p):.3f}',f'{mean(w):.3f}',f'{mean(k):.3f}',signed(mean(k)-mean(w)),
                       f'{mean(j):.3f}',signed(mean(j)-mean(k)),
                       ' / '.join(str(sum(int(r[a]) for r in j)) for a in ('added','lost'))])
check('S5',s5,2,1)

s6=[]
for m in ('kmeans','spectral','Warm','KMU','AllScale','P','Warm','KMU','CellWardSplit','CellMSC','CellLloyd','CellSphere','AllScale'):
    arm='TSNE2' if 2<=len(s6)<5 else 'OmniAdapt'
    s6.append([f'{mean(get(ds,arm,m),k):.{n}f}' for ds in datasets for k,n in [('acc',2),('ari',4),('nmi',4)]])
check('S6',s6,1,2)
s7=[]
for stage in '23':
    for m in ('Warm','KMU','AllScale'):
        line=[]
        for ds in datasets:
            r=get(ds,'OmniAdapt',m,0,stage)
            std=stdev(float(z['acc']) for z in r)
            line+=[f'{mean(r):.2f} ± {std:.2f}',f'{mean(r,"split"):,.1f}',f'{mean(r,"merge"):,.1f}']
        s7.append(line)
check('S7',s7,1,2)
s12=[]
summary=read(small/'summary.csv')
for mode in ('Natural','Stress'):
    for method in ('KMU','Joint','Size','AllScale'):
        line=[]
        for ds in ('Cal','Flo'):
            r,=[x for x in summary if (x['dataset'],x['arm'],x['condition'],x['method'])==(ds,'OmniAdapt',mode,method)]
            line+=[f'{float(r["acc"]):.3f}',r['small_kept']+'/'+r['exposed'],r['target_covered']+'/'+r['target']]
        s12.append(line)
check('S12',s12,2,2)

