"""Post-freeze scoring. One row per paired query, arm, rotation and method, with identity-matched endpoints."""
from predict import R,P,sha,inf,j,arms,seeds,methods,validcode
import csv,json,collections
from pathlib import Path
import numpy as np
from src import metrics as met
from threadpoolctl import threadpool_limits
O=R/'results'
def write(name,rows):
    with (O/(name+'.csv')).open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def pct(a,b):return 100*a/b if b else None
def keyed(rows,*keys):
    d=collections.defaultdict(list)
    for r in rows:d[tuple(r[x]for x in keys)].append(r)
    return d
def av(a):return sum(a)/len(a)
def check():
    q=R/'checks/frozen.json'
    lock=json.loads(q.read_text())
    # A release can omit input embeddings. Never skip a prediction or upstream bank.
    absent=[]
    for nm,h in lock.items():
        if nm.startswith("input/") and not (R/nm).exists():
            absent.append(nm)
            continue
        assert sha(R/nm)==h,nm
    if absent:
        assert len(absent)==24 and not (R/"input").exists()
        print("Archive-only scoring: the 24 feature matrices are omitted. Prediction, bank, split and holdout digests checked.")
    assert sum(n.startswith('pred/')and n.endswith('.npz')for n in lock)==240
    split=json.loads((R/'checks/splits.json').read_text('utf8'))
    assert sha(R/'scripts/split.py')==split['script'] and sha(R/'PLAN.md')==split['plan']
    print('verified',sha(q))
    for ds in ('Cal','Flo'):
        for task,ref in split[ds]['tasks'].items():
            assert sha(R/f'holdout/{task}.npz')==ref['holdout']
    return split
def per(task,ref,arm,seed,out,details,blinds,pairs):
    ds=task[:3];panel=task[:4];cond=task.split('_')[1]
    meta=dict(dataset=ds,condition='Natural'if cond=='Natural'else 'Stress',arm=arm,panel=panel,pool=task,seed=seed)
    path=R/'pred'/f'{task}_{arm}_{seed}.npz'
    log=json.loads(path.with_suffix('.json').read_text())
    assert log['code']==validcode() and log['sha']==sha(path)
    with np.load(path)as f,np.load(R/f'holdout/{task}.npz')as u:
        d=dict(f); y=u['y'];names=u['names'];thin=u['thin']
        assert np.array_equal(d['ids'],u['ids'])
    k=ref['k'];n=ref['n'];M=(2*n+k)//(2*k)
    assert n==len(y)and log['scale']==M and np.array_equal(np.unique(y),np.arange(k))
    C,base,w,inv=d['C'],d['base'],d['w'],d['inv']
    old=d['KMU'].astype(int);T=inf.table(y,old,k)
    assert np.array_equal(C[:,base].argmax(1)[inv],old)
    small=2*T.sum(0)<=M
    target=(2*T.sum(1)<=M)if cond=='Natural'else thin
    repmatrix=inf.represented(T);ini=repmatrix.any(1)
    orig=repmatrix[:,small].any(1); pos=repmatrix.argmax(1)
    logs={v['position']:v for v in log['blind']}
    assert set(logs)==set(np.flatnonzero(small))
    regs={};rep={};kept={};succ={};guard={};stats={};canon={}
    for m in ['KMU',*methods]:
        p=d[m].astype(int);canon[m]=inf.canon(p)
        a=met.counts(y,p,k);r=inf.represented(a)[:-1].any(1);rep[m]=r
        cont=inf.represented(inf.table(old,p,k)).any(1)
        if m=='KMU':
            reg=np.zeros(k,bool);lg=dict(status=None,value=None,rows=None,reused=None,seconds=None,gap=None)
        else:
            sel=d['sel_'+m];B=d['H_'+m];lg=log['solver'][m]
            assert j.valid(C,B,k,sel)
            assert np.array_equal(canon[m],inf.canon(C[:,sel].argmax(1)[inv]))
            reg=B[:,base].sum(0).astype(bool)
            assert np.all(cont[reg])
            if m=='Joint':assert not reg[small].any()
            else:
                for i,l in logs.items():assert reg[i]==(l[m] is not None)
        regs[m]=reg;succ[m]=cont
        _,hits=met.match(y,p,k)
        spl,mer=met.errors(a)
        row=dict(**meta,method=m,n=n,k=k,M=M,hits=hits,acc=pct(hits,n),ari=met.adjusted_rand_score(y,p),nmi=met.normalized_mutual_info_score(y,p),
            split=spl,merge=mer,old=int(ini.sum()),kept=int((ini&r).sum()),added=int((~ini&r).sum()),lost=int((ini&~r).sum()),
            small=int(small.sum()),registered=int(reg[small].sum()),successor=int(cont[small].sum()),exposed=int(orig.sum()),
            small_kept=int((orig&r).sum()),target=int(target.sum()),target_covered=int((target&r).sum()),
            target_old=int((target&ini).sum()),target_old_kept=int((target&ini&r).sum()),target_added=int((target&~ini&r).sum()),
            same_as_all=int(np.array_equal(canon[m],inf.canon(d['AllScale']))),solver=lg['status'],gap=lg['gap'],reused=lg['reused'],objective=lg['value'],seconds=lg['seconds'])
        stats[m]=row
        out.append(row)
    for i,l in logs.items():
        ids=lambda m: l[m] if l[m]is not None else []
        if ids('Size'):assert set(ids('AllScale'))<=set(ids('Size'))
        diff='none' if not ids('AllScale') else ('new' if not ids('Size')else ('tighter' if len(ids('AllScale'))<len(ids('Size'))else 'same'))
        match=np.flatnonzero(repmatrix[:,i])
        mm=int(match[0]) if len(match)else None
        rec=dict(**meta,col=i,size=int(T.sum(0)[i]),M=M,scales=' '.join(map(str,l['scales'])),size_choices=len(ids('Size')),all_choices=len(ids('AllScale')),change=diff,
            original=names[mm]if mm is not None else '')
        for m in methods:
            rec[m+'_succ']=int(succ[m][i])
            rec[m+'_kept']=int(rep[m][mm])if mm is not None else None
        blinds.append(rec)
    for i in range(k):
        rec=dict(**meta,label=names[i],n_y=int(T[i].sum()),target=int(target[i]),old=int(ini[i]),small_rep=int(orig[i]),
            initial_position=int(pos[i])if ini[i]else None,initial_size=int(T[:,pos[i]].sum())if ini[i]else None)
        for m in methods:rec[m]=int(rep[m][i])
        details.append(rec)
    for a,b in [('Joint','Size'),('Size','AllScale'),('Joint','AllScale')]:
        saved=rep[b]&~rep[a]; harmed=rep[a]&~rep[b]
        feasible=j.valid(C,d['H_'+b],k,d['sel_'+a])
        if not feasible:assert not np.array_equal(canon[a],canon[b])
        rec=dict(**meta,baseline=a,variant=b,same=int(np.array_equal(canon[a],canon[b])),infeasible=int(not feasible),
            strict_cost=int(stats[a]['objective']>stats[b]['objective']),exposed=int(orig.sum()),
            saved=int((saved&orig).sum()),harmed=int((harmed&orig).sum()),old_saved=int((saved&ini).sum()),old_harmed=int((harmed&ini).sum()),
            extra_new=int((saved&~ini).sum()),missed_new=int((harmed&~ini).sum()),acc_delta=stats[b]['acc']-stats[a]['acc'],
            hits_delta=stats[b]['hits']-stats[a]['hits'])
        pairs.append(rec)
def main():
    split=check();O.mkdir(exist_ok=True)
    out=[];details=[];blinds=[];pairs=[]
    for ds in ('Cal','Flo'):
        for task,ref in split[ds]['tasks'].items():
            for arm in arms:
                for s in seeds:per(task,ref,arm,s,out,details,blinds,pairs)
    assert len(out)==960
    write('starts',out);write('class_events',details);write('small_clusters',blinds);write('paired',pairs)
    key=['dataset','condition','arm']
    groups=keyed(details,*key);summary=[];effects=[];panelrows=[];crow=[]
    for k,u in keyed(out,*key,'method').items():
        ds,cond,arm,m=k
        a=groups[k[:3]]
        classes=keyed([r for r in a if r['small_rep']],'label')
        rates=[av([r[m if m!='KMU'else 'old']for r in y]) for y in classes.values()]
        row=dict(zip(key+['method'],k));row['rotations']=len(u)
        for field in ['acc','ari','nmi','split','merge']:row[field]=av([r[field]for r in u])
        for field in 'old kept added lost small registered successor exposed small_kept target target_covered target_old target_old_kept target_added same_as_all'.split():
            row[field]=sum(r[field]for r in u)
        row.update(keep_pct=pct(row['kept'],row['old']),successor_pct=pct(row['successor'],row['small']),small_pct=pct(row['small_kept'],row['exposed']),target_pct=pct(row['target_covered'],row['target']),exposed_classes=len(classes),class_macro=100*av(rates) if rates else None)
        summary.append(row)
    write('summary',summary)
    for k,u in keyed(pairs,*key,'baseline','variant').items():
        a,b=k[-2:];g=groups[k[:3]]
        classes=keyed([r for r in g if r['small_rep']],'label')
        diff=[]
        for (c,),rs in classes.items():
            v=av([r[b]-r[a]for r in rs]);diff.append(v)
            crow.append(dict(zip(key+['baseline','variant'],k))|dict(panel=rs[0]['panel'],label=c,exposures=len(rs),kept_before=sum(r[a]for r in rs),kept_after=sum(r[b]for r in rs),change_pp=100*v))
        panels=[]
        for (p,),rs in keyed(u,'panel').items():
            row=dict(zip(key+['baseline','variant'],k))|dict(panel=p)
            for field in ['exposed','saved','harmed','old_saved','old_harmed','hits_delta']:row[field]=sum(x[field]for x in rs)
            row['acc_delta']=av([x['acc_delta']for x in rs])
            panelrows.append(row)
            if row['exposed']:panels.append(row['saved']-row['harmed'])
        r=dict(zip(key+['baseline','variant'],k))
        for field in 'same infeasible strict_cost exposed saved harmed old_saved old_harmed extra_new missed_new hits_delta'.split():r[field]=sum(x[field]for x in u)
        r.update(rotations=len(u),exposed_classes=len(classes),macro_delta_pp=100*av(diff)if diff else None,exposed_panels=len(panels),
            positive_panels=sum(q>0 for q in panels),negative_panels=sum(q<0 for q in panels),acc_delta_pp=av([x['acc_delta']for x in u]))
        enough=len(classes)>=10 and len(panels)>=2
        improved=enough and r['saved']>r['harmed'] and r['macro_delta_pp']>0 and r['positive_panels']>=2
        cost=r['old_saved']<r['old_harmed']or r['acc_delta_pp']<0
        r.update(evidence='insufficient' if not enough else ('improved_with_cost'if improved and cost else 'improved' if improved else 'unsupported'))
        effects.append(r)
    write('effects',effects);write('panels',panelrows)
    if crow:write('by_class',crow)
    quality=dict(rotations=len(out)//4,optimizations=sum(r['method']!='KMU'and not r['reused']for r in out),
        reused=sum(bool(r['reused'])for r in out),nonoptimal=sum(r['solver']not in (None,0)for r in out),
        frozen=sha(R/'checks/frozen.json'),score=sha(Path(__file__)),metrics=sha(met.__file__))
    (O/'verification.json').write_text(json.dumps(quality,indent=2));print(quality)
if __name__=='__main__':
    with threadpool_limits(1):main()
