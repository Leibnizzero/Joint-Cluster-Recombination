"""Optional numerical replication of Table 5 from authorized, unpacked images.

Run after prepare. Never writes into the sealed experiment. Experiment construction
uses the archived indices, including the historically defined stress cases.
"""
from pathlib import Path
import argparse, json, sys, shutil
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
CORE=HERE.parent/'Semantic-Recoverability'
sys.path.insert(0,str(CORE))
from extract import engine, preprocess, sha


def files(data,kind):
    if kind=='Cal':
        by_name={(p.parent.name,p.name):p for p in (data/'101_ObjectCategories').glob('*/image_*.jpg')
                 if p.parent.name!='BACKGROUND_Google'}
        assert len(by_name)==8677, 'Check the original Caltech-101 object directories.'
        return {i:by_name[n] for i,n in enumerate(sorted(by_name),1)}
    return {i:data/'jpg'/f'image_{i:05d}.jpg' for i in range(1,8190)}


def rebuild(a):
    w=HERE.parent/'scale_refit'
    w.mkdir(exist_ok=False)
    shutil.copytree(CORE/'src',w/'Semantic-Recoverability/src')
    dest=w/'KSmall01'
    shutil.copytree(HERE/'scripts',dest/'scripts')
    shutil.copyfile(HERE/'PLAN.md',dest/'PLAN.md')
    for n in ['input','pred','checks']:
        (dest/n).mkdir()
    bank=dest/'scripts/bank.py'
    text=bank.read_text('utf8')
    assert "up.P=P/'OmniPair_v1'" in text
    bank.write_text(text.replace("up.P=P/'OmniPair_v1'","up.P=P.parent/'Semantic-Recoverability'"),'utf8')
    original=json.loads((HERE/'checks/splits.json').read_text('utf8'))
    manifest={k:original[k] for k in ('plan','script')}
    get=engine(a)
    for kind in ('Cal','Flo'):
        paths=files(a.data,kind)
        indices={}
        for name in original[kind]['tasks']:
            with np.load(HERE/'indices'/(name+'.npz'),allow_pickle=False) as z:
                ids=dict(z)
            assert not set(ids['ids']).intersection(ids['sid'])
            indices[name]=ids
        needed=sorted({int(i) for iv in indices.values() for key in ['ids','sid'] for i in iv[key]})
        feat={}
        for start in range(0,len(needed),16):
            batch=needed[start:start+16]
            x=np.zeros((16,3,224,224),np.float32)
            for j,i in enumerate(batch):
                with Image.open(paths[i]) as im:
                    x[j]=preprocess(im)
            z=np.asarray(get(x)[:len(batch)],dtype='f8')
            assert z.shape==(len(batch),768) and np.isfinite(z).all() and np.all(np.linalg.norm(z,axis=1)>0)
            z/=np.linalg.norm(z,axis=1,keepdims=True)
            feat.update(zip(batch,z))
        tasks={}
        for name,iv in indices.items():
            p=dest/'input'/(name+'.npz')
            np.savez(p,x=np.stack([feat[i] for i in iv['ids']]),sx=np.stack([feat[i] for i in iv['sid']]),**iv)
            tasks[name]=dict(input=sha(p),n=len(iv['ids']),k=int(iv['k']),holdout=original[kind]['tasks'][name]['holdout'])
        manifest[kind]=dict(tasks=tasks)
    (dest/'checks/splits.json').write_text(json.dumps(manifest,indent=2),'utf8')
    shutil.copytree(HERE/'holdout',dest/'holdout')
    print('Unlabeled inputs prepared at',dest)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--dino',type=Path,default=CORE/'dinov2')
    parser.add_argument('--weights',type=Path,default=CORE/'dinov2_vitb14_pretrain.pth')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.set_defaults(onnx=None)
    rebuild(parser.parse_args())
