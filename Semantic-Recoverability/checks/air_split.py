"""Optional independent split audit. Uses benchmark annotations, never part of clustering."""
from pathlib import Path
import argparse,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.io_utils import DATA,np,read,splits,load


def verify(data):
    d=read(DATA/'evaluation/air_class_ids.json')
    known,new=d['known_indices'],d['novel_indices']
    assert len(known)==len(new)==50 and sorted(known+new)==list(range(100))
    ann=[]
    for name in ['trainval','test']:
        with (data/f'images_variant_{name}.txt').open(encoding='utf8',newline='')as h:
            items=[l.split(' ',1)for l in h]
        names,idx=np.unique([s for _,s in items],return_inverse=True)
        if ann:assert np.array_equal(names,last)
        last=names
        ann.append({int(pair[0]):int(k) for pair,k in zip(items,idx)})
    train,test=ann
    assert len(train)==6667 and len(test)==3333 and set(train).isdisjoint(test)
    rng=np.random.default_rng(0)
    sup=[int(i)for k in known for i in rng.permutation([i for i in train if train[i]==k])[:5]]
    sy=[known.index(train[i])for i in sup]
    old=sorted(i for i in test if test[i]in known)
    novel=[i for i in test if test[i]in new]
    bg=np.random.default_rng(0).permutation(old)[:len(old)//5].tolist()
    ids=np.random.default_rng(0).permutation(sorted(bg+novel)).tolist()
    y=[new.index(test[i])if test[i]in new else 50 for i in ids]
    s=splits('air')
    assert s['ids'].tolist()==ids and s['sid'].tolist()==sup and s['sy'].tolist()==sy
    assert load(DATA/'evaluation/air.npz')['y'].tolist()==y
    print('Aircraft split verified',len(sup),len(novel),len(bg))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path,help='fgvc-aircraft-2013b/data')
    verify(p.parse_args().data)
