"""Frozen paired upstream. Labels of query samples never read here."""
import os
for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import sys,hashlib,json,time
import numpy as np
R=Path(__file__).resolve().parents[1];P=R.parent
sys.path.insert(0,str(P/'Semantic-Recoverability'))
from src.alignment import canon
from src import upstream as up
from threadpoolctl import threadpool_limits
import torch,scipy,sklearn
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
seeds=[0,17,43,71,101]
if __name__=='__main__':
    torch.set_num_threads(1)
    up.P=P/'OmniPair_v1'
    net,reduce,_=up.initialize()
    manifest=json.loads((R/'checks/splits.json').read_text('utf8'))
    assert sha(R/'PLAN.md')==manifest['plan']
    (R/'bank').mkdir(exist_ok=True)
    with threadpool_limits(1):
        for ds in sys.argv[1:] or ['Cal','Flo']:
            for name,ref in manifest[ds]['tasks'].items():
                tic=time.perf_counter()
                p=R/'input'/f'{name}.npz';q=R/'bank'/p.name
                assert sha(p)==ref['input']
                stamp=q.with_suffix('.json')
                if stamp.exists():
                    m=json.loads(stamp.read_text())
                    assert m['sha']==sha(q) and m['script']==sha(Path(__file__)) and m['input']==sha(p)
                    continue
                with np.load(p)as f:a=dict(f)
                assert set(a)==set('x ids sx sy sid k'.split())
                out=dict(ids=a['ids']);logs=[]
                for s in seeds:
                    pair,meta=up.pair(net,reduce,a['x'],a['sx'],a['sy'],int(a['k']),s)
                    for arm,v in pair.items():out[f'{arm}_{s}']=canon(v)
                    logs.append(meta)
                np.savez_compressed(q,**out)
                stamp.write_text(json.dumps(dict(input=sha(p),sha=sha(q),logs=logs,script=sha(Path(__file__)),upstream=sha(Path(up.__file__)),
                    versions=[sys.version,np.__version__,torch.__version__,sklearn.__version__,scipy.__version__]),indent=2))
                print(name,'bank complete',round(time.perf_counter()-tic,2),flush=True)
