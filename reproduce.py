"""Article entry point. Only the replay mode and optional checks need dependencies."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
CORE = 'Semantic-Recoverability'
if not __debug__ or sys.flags.optimize:
    raise SystemExit('Use Python without -O: the audit relies on assertions.')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify():
    index = json.loads((ROOT/'SHA256.json').read_text('utf8'))
    for name, expected in index.items():
        p = ROOT/name
        if not p.is_file() or sha(p) != expected:
            raise RuntimeError('Missing or altered file: '+name+' (check for line-ending conversion)')
    print('Verified', len(index), 'release inputs.', flush=True)
    return index


def prepare(folder, index):
    folder.mkdir(parents=True, exist_ok=False)
    for key in index:
        if key.startswith((CORE+'/', 'KSmall01/', 'paper/', 'tables/')):
            p = folder/key
            p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT/key, p)
    for key in index:
        if not key.startswith('archives/') or not key.endswith('.zip'):
            continue
        with zipfile.ZipFile(ROOT/key) as z:
            for name in z.namelist():
                path = PurePosixPath(name)
                if (path.is_absolute() or '..' in path.parts or '\\' in name or ':' in name or
                        path.parts[0] not in {CORE,'KSmall01','audit'} or
                        path.suffix not in {'.csv','.json','.jsonl','.txt','.npz','.zip','.npy','.md'}):
                    raise RuntimeError('Invalid artifact: '+name)
                out = folder/path
                out.parent.mkdir(exist_ok=True,parents=True)
                with out.open('xb') as f:
                    f.write(z.read(name))
    engine = folder/CORE
    items={p.relative_to(engine).as_posix():sha(p) for p in sorted(engine.rglob('*')) if p.is_file()}
    (engine/'manifest.json').write_text(json.dumps(items,indent=2),encoding='utf8')
    print('Prepared',folder,flush=True)


def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def air(folder):
    records = rows(folder/CORE/'data/theory/aircraft_cost_intervals.csv')
    assert len(records)==len({(r['uid'],r['q']) for r in records})==394
    result=[]
    for mode in ('L2','all','positive'):
        c=[0]*6
        for r in records:
            f,g,a,b,B = (int(r[k]) for k in ('full_lb','full_ub',mode+'_lb',mode+'_ub','B'))
            assert f<=g and a<=b and a<=g
            c[0 if b<f else 1 if f==g==a==b else 2]+=1
            if int(r['boundary']):
                assert B<f
                c[3 if B<a else 4 if b<=B else 5]+=1
        assert sum(c[3:])==10
        result.append(list(map(str,c)))
    return result


def run(cwd, *args):
    print('>',*map(str,args),flush=True)
    subprocess.run([sys.executable,'-X','utf8','-B',*args], cwd=cwd, check=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=['verify','quick','replay','prepare'])
    ap.add_argument('--out',type=Path)
    ap.add_argument('--centers',action='store_true',help='Recompute pre-recycling results and check KMU for 240 rotations')
    args=ap.parse_args()
    if args.centers and args.mode!='replay': ap.error('--centers requires replay')
    index=verify()
    if args.mode=='verify':return
    w=(args.out or ROOT/'runs'/args.mode).resolve()
    if w.exists():ap.error('Destination exists. Specify --out with a new directory.')
    prepare(w,index)
    if args.mode=='prepare':return
    core=w/CORE
    data=w/'audit'
    tables=w/'tables'
    ref=w/'paper'
    dst=w/'reconstructed'
    dst.mkdir()
    if args.mode=='replay':
        legacy=w/'Semantic-Recoverability-validation'/'paper'
        run(core,'checks/test_protocol.py','-v')
        run(core,'run.py','replay','--out',legacy)
        run(core,'checks/verify_counts.py')
        run(w/'KSmall01','scripts/score.py')
        for key in ('per_start.csv','per_bank.csv'):
            shutil.copyfile(legacy/key,data/key)
        shutil.copyfile(w/'KSmall01/results/summary.csv',data/'summary.csv')
        if args.centers:
            run(w,ref/'replay_centers.py',core,data)
        run(w,ref/'paper_checks.py')
    sys.path.insert(0,str(ref))
    import check_results as check
    rec=check.build(data)
    reference=check.matrix(tables/'T6.csv')
    rec['T6']=reference[:2]+[[label[0]]+v for label,v in zip(reference[2:],air(w),strict=True)]
    if args.mode=='replay':
        assert rec['T6']==check.matrix(legacy/'T6.csv')
    verified=[]
    for name,table in rec.items():
        dest=dst/(name+'.csv')
        dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open('w',encoding='utf-8-sig',newline='') as f:
            csv.writer(f).writerows(table)
        fixture=tables/(name+'.csv')
        if fixture.exists():
            expected=check.matrix(fixture)
            assert table==expected,(name,[(a,b)for a,b in zip(table,expected)if a!=b][:2])
            verified.append(name)
    assert all(f'T{i}' in verified for i in range(1,7))
    report=dict(mode=args.mode,main_and_index=sorted(verified),other_supplements_checked=args.mode=='replay',
                prior_centers_recomputed=args.centers,inputs=sha(ROOT/'SHA256.json'))
    (w/'checks.json').write_text(json.dumps(report,indent=2),'utf8')
    print('PASS',args.mode,sorted(verified),'Output:',dst,flush=True)


if __name__=='__main__':
    for env in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','LOKY_MAX_CPU_COUNT'):
        os.environ[env]='1'
    main()
