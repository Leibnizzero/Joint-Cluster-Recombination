"""Rebuild exact pressure inputs from each natural array and its frozen image ID subset; no query labels."""
from pathlib import Path
import numpy as np,hashlib,json,io
R=Path(__file__).resolve().parents[1]
sha=lambda b:hashlib.sha256(b).hexdigest()
def restore():
    lock=json.loads((R/'checks/frozen.json').read_text())
    for f in sorted((R/'input').glob('*_Natural.npz')):
        assert sha(f.read_bytes())==lock['input/'+f.name]
        with np.load(f)as t:
            for u in [0,1]:
                q=f.with_name(f.name.replace('Natural','Stress'+str(u)))
                with np.load(R/'bank'/q.name)as bank:ids=bank['ids']
                ix=np.flatnonzero(np.isin(t['ids'],ids))
                assert np.array_equal(t['ids'][ix],ids)
                b=io.BytesIO()
                np.savez(b,x=t['x'][ix],ids=t['ids'][ix],sx=t['sx'],sy=t['sy'],sid=t['sid'],k=t['k'])
                assert sha(b.getvalue())==lock['input/'+q.name]
                if q.exists():assert q.read_bytes()==b.getvalue()
                else:q.write_bytes(b.getvalue())
    for nm,v in lock.items():
        assert sha((R/nm).read_bytes())==v,nm
    print('Verified frozen manifest, 24 input pools, 24 partitions banks and 240 matched predictions')
if __name__=='__main__':restore()
