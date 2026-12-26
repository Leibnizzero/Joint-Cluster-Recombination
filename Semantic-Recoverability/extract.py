"""Optional extraction on the supplied image IDs. Never constructs or changes the route."""
import argparse,os,pickle
from PIL import Image
from src.pixels import preprocess
from src.io_utils import ROOT,TASK,Path,np,sha,read,save,splits,sys,features
META=read(ROOT/'configs/images.json')


def reader(kind,path):
    if kind=='cifar':
        pieces=[]
        for name in ['train','test']:
            f=path/name
            if sha(f)!=META['cifar'][name]:raise ValueError('Unexpected CIFAR pickle')
            with f.open('rb')as h:
                pieces.append(pickle.load(h,encoding='bytes')[b'data'])
        data=np.concatenate(pieces).reshape(-1,3,32,32).transpose(0,2,3,1)
        return lambda i:preprocess(Image.fromarray(data[i]))
    if kind=='cub':
        f=path/'images.txt'
        if sha(f)!=META['cub']:raise ValueError('CUB metadata mismatch. Preserve original line endings.')
        names={int(i):n for i,n in (l.split(maxsplit=1) for l in f.read_text('utf8').splitlines())}
    else:hashes=read(ROOT/'configs/air_sha256.json')
    def get(i):
        f=path/'images'/(names[i] if kind=='cub' else f'{i:07d}.jpg')
        if not f.resolve().is_relative_to(path.resolve()):raise ValueError('Invalid image path')
        if kind=='air' and sha(f)!=hashes[str(i)]:raise ValueError('Aircraft JPEG mismatch')
        with Image.open(f)as im:return preprocess(im)
    return get


def engine(args):
    if args.onnx:
        import onnxruntime as ort
        assert sha(args.onnx)==META['onnx']['sha']
        opts=ort.SessionOptions()
        opts.enable_mem_pattern=False
        opts.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        opts.intra_op_num_threads=4
        provider='DmlExecutionProvider' if args.device=='dml' else 'CPUExecutionProvider'
        assert provider in ort.get_available_providers() and args.device!='cuda'
        sess=ort.InferenceSession(str(args.onnx),sess_options=opts,providers=[provider])
        extra={'masks':np.array(False,dtype=np.bool_)} if len(sess.get_inputs())>1 else {}
        return lambda b:sess.run(['cls'],{'image':b,**extra})[0]
    import torch
    assert args.device!='dml' and sha(args.weights)==META['download']['sha256']
    assert (args.dino/'dinov2/hub/backbones.py').is_file()
    os.environ['XFORMERS_DISABLED']='1'
    sys.path.insert(0,str(args.dino.resolve()))
    from dinov2.hub.backbones import dinov2_vitb14
    net=dinov2_vitb14(pretrained=False)
    net.load_state_dict(torch.load(args.weights,map_location='cpu',weights_only=True),strict=True)
    net.eval().to(args.device)
    @torch.inference_mode()
    def infer(b):
        return net(torch.from_numpy(b).to(args.device)).cpu().numpy()
    return infer


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--tasks',nargs='+',choices=list(TASK),required=True)
    p.add_argument('--data',type=Path,required=True,help='parent of cifar-100-python, CUB_200_2011 and fgvc-aircraft-2013b')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--onnx',type=Path)
    p.add_argument('--dino',type=Path,default=ROOT/'dinov2')
    p.add_argument('--weights',type=Path,default=ROOT/'dinov2_vitb14_pretrain.pth')
    p.add_argument('--device',choices=['cpu','cuda','dml'],default='cpu')
    a=p.parse_args()
    get_features=engine(a)
    a.out.mkdir(exist_ok=False,parents=True)
    dirs={'air':'fgvc-aircraft-2013b/data','cifar':'cifar-100-python','cub':'CUB_200_2011'}
    for ds,d in dirs.items():
        names=[t for t in a.tasks if TASK[t]['dataset']==ds]
        if not names: continue
        get=reader(ds,a.data/d)
        images={}
        for t in names:
            rows=splits(t)
            need=[int(i)for i in np.r_[rows['sid'],rows['ids']] if i not in images]
            for i in range(0,len(need),16):
                ix=need[i:i+16]
                b=np.zeros((16,3,224,224),'f4')
                b[:len(ix)]=np.stack([get(j)for j in ix])
                x=get_features(b)[:len(ix)].astype('f8')
                assert x.shape==(len(ix),768) and np.isfinite(x).all()
                x/=np.linalg.norm(x,axis=1,keepdims=True)
                images.update(zip(ix,x,strict=True))
                if i%512==0:print(t,i,len(need),flush=True)
            pack={k:np.stack([images[j]for j in rows[idkey]]) for k,idkey in [('x','ids'),('sx','sid')]}
            np.savez_compressed(a.out/(t+'.npz'),**rows,**pack)
            features(t,a.out,True)
    save(a.out/'extraction.json',dict(tasks=a.tasks,device=a.device,backend='onnx' if a.onnx else 'torch',
        model=sha(a.onnx or a.weights),files={t:sha(a.out/(t+'.npz'))for t in a.tasks}))

if __name__=='__main__':main()
