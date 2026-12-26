import time
import numpy as np
from pathlib import Path
import hashlib,sys,os,torch
from sklearn.cluster import KMeans
P=Path(__file__).resolve().parents[1]
sha=lambda b:hashlib.sha256(b).hexdigest()
digest=lambda p:sha(p.read_bytes())


def initialize():
    marks={}
    sys.path.insert(0,str(P/'upstream'))
    from omnigcd.models.gcdformer import GCDFormer
    from omnigcd.eval.pipeline import reduce_features
    ckpt=P/'upstream/checkpoints/omnigcd_gcdformer.pt'
    if digest(ckpt)!='0f74f82d687f7598440f9a033ef4ee1ad9e7d623d6b08456a19d7ca3ac7918a2':raise RuntimeError('checkpoint fingerprint')
    os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD']='1'
    torch.manual_seed(0)
    net=GCDFormer.load_checkpoint(str(ckpt),map_location='cpu').eval()
    assert type(net).__name__=='LegacyGCDFormer' and len(net.h)==6
    assert net.config.input_dim==net.config.output_dim==2 and net.config.n_head==4
    assert all(torch.isfinite(t).all() for t in net.state_dict().values())
    print('official model',type(net).__name__,'parameters',sum(t.numel() for t in net.parameters()),flush=True)
    return net,reduce_features,marks

def pair(net,reduce_features,X,S,Y,k,seed):
    ns=len(Y);n=len(X)
    assert len(S)==ns and np.min(Y)>=0 and np.max(Y)<999
    labels=np.r_[Y+1,np.zeros(n,dtype='i8')].astype('i8')
    mask=np.r_[np.zeros(ns),np.ones(n)].astype('i8')
    assert np.all(labels[ns:]==0) and np.all(mask[ns:]==1)
    joined=np.concatenate([S,X]).astype('f4')
    tic=time.perf_counter()
    low=reduce_features(joined,method='tsne',n_components=2,seed=seed)
    mid=time.perf_counter()
    with torch.inference_mode():
        out=net(torch.from_numpy(low).float()[None],torch.from_numpy(labels)[None],torch.from_numpy(mask)[None])[0].numpy()
    assert out.shape==low.shape==(ns+n,2) and np.isfinite(out).all()
    duration=time.perf_counter()-mid
    # The official public NumPy kmeans uses random rows without replacement.
    # Match the rows explicitly and use sklearn for both readouts.
    ix=np.random.default_rng(seed).choice(n,k,replace=False)
    result={};meta=dict(seed=seed,k=k,query_count=n,support_count=ns,indices=ix.tolist(),
        latent_sha=sha(low.tobytes()),output_sha=sha(out.tobytes()),tsne_s=mid-tic,model_s=duration)
    for name,points in [('TSNE2',low[ns:]),('OmniAdapt',out[ns:])]:
        points=np.ascontiguousarray(points,dtype='f8')
        timer=time.perf_counter()
        estimator=KMeans(n_clusters=k,init=points[ix].copy(),n_init=1,max_iter=300,random_state=seed,algorithm='lloyd')
        pred=estimator.fit_predict(points)
        if len(np.unique(pred))!=k:raise ValueError('empty cluster; no replacement seed')
        meta[name]=dict(kmeans_s=time.perf_counter()-timer,iterations=estimator.n_iter_,inertia=estimator.inertia_)
        result[name]=pred.astype('i8')
    return result,meta
