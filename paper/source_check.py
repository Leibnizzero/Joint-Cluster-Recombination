"""Post hoc replay. Add every one-source inequality in Eq. 22 to L2+.
Use only saved witnesses. Passing witness = upper bound, never a proof of optimum.
"""
import sys, csv, zipfile, json
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow
here=Path(__file__).resolve().parent
root=here.parent
if not (root/'Semantic-Recoverability').is_dir(): root=Path.cwd()
sys.path.insert(0,str(root/'Semantic-Recoverability'))
from src.proofs import check_relax,D
from src.io_utils import read,rows
tables={t['uid']:np.array(t['A'],dtype='i8')for t in read(D/'air_start/tables.json')}
official={(r['uid'],int(r['q'])):r for r in rows(D/'aircraft_cost_intervals.csv')}
records=[];proof={}
with zipfile.ZipFile(D/'air_trials.zip')as z:
    for file in sorted(z.namelist()):
        record=json.loads(z.read(file))
        uid,q=record['row']['uid'],record['row']['q']
        r=official[uid,q];A=tables[uid];k=A.shape[1];lb=int(r['full_lb'])
        candidates=[];valid=0
        for mode in ['positive','all','L2']:
            for idx,t in enumerate(record['log'][mode]):
                if not t.get('aux') or not check_relax(A,q,mode,t):continue
                a=t['aux'];e,h,g=[np.array(a[s],dtype='i8') for s in ['e','h','g']]
                C=A[:-1].copy()
                for i,j in a['match']:C[i,j]=0
                if h.sum()>np.minimum(C[h>0].sum(0),e).sum():continue
                assert check_relax(A,q,'positive',t)
                valid+=1
                compulsory=np.maximum(0,h[:,None]-(C.sum(1)[:,None]-C)).sum(0)
                if np.any(compulsory>e):continue
                graph=np.zeros((2*k+2,2*k+2),'i8');graph[0,1:k+1]=h
                graph[1:k+1,k+1:-1]=C;graph[k+1:-1,-1]=e
                gap=int(h.sum()-maximum_flow(csr_matrix(graph),0,2*k+1).flow_value)
                candidates.append((int(e.sum()),mode,idx,gap))
        cost,mode,idx,gap=min(candidates) if candidates else (None,None,None,None)
        strict=cost is not None and cost<lb
        if strict:
            assert gap>0
            proof[uid+'_'+str(q)]=dict(file=file,mode=mode,trial=idx,aux=record['log'][mode][idx]['aux'],cost=cost,full_lb=lb,gap=gap)
        records.append(dict(uid=uid,q=q,boundary=r['boundary'],first=r['positive_result'],valid=valid,passed=len(candidates),witness=cost,
                            full_lb=lb,strict=int(strict),gap=gap,wrong_budget=int(strict and cost<=int(r['B'])<lb)))
assert len(set((r['uid'],r['q'])for r in records))==len(records)==394
with (here/'source_check.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
(here/'source_witness.json').write_text(json.dumps(proof),encoding='utf-8')
print(len(records),Counter(r['uid']for r in records if r['strict']))
print('witness coverage',sum(r['passed']>0 for r in records),'strict',len(proof),'reverse budget',sum(r['wrong_budget']for r in records))
for r in records:
    if r['boundary']=='1':print(r['uid'],r['q'],r['witness'],r['full_lb'],r['gap'],r['wrong_budget'])
