import sys,unittest,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.io_utils import ROOT,DATA,BANKS,STAGES,ARMS,TASK,read,features,load,seal,checkseal,np,splits,predname
from src.alignment import represented,canon
from src.predict import get_bank
from src.evaluate import check_columns,labels
from src.joint import radial
from src.prefix import build_rows


class TestProtocol(unittest.TestCase):
    def test_strict(self):
        T=np.array([[5,0],[0,3],[5,2]])
        self.assertEqual(represented(T)[:-1].tolist(), [[False,False],[False,True]])
        self.assertEqual(radial(np.array([1,2,3,4]),4,5).tolist(),[0,0,1,2])

    def test_small_cluster(self):
        # At M=4 no size-two group can have a strict majority. Prefix 2 registers it.
        w=np.array([2,6]);P=np.eye(2,dtype=int);base=np.arange(2)
        ranks=np.array([[0,0,1,1,1,1,1,1],[1,1,1,1,1,1,0,0]])
        rows,records=build_rows(P,w,base,ranks,4,np.array([[0,1]]))
        self.assertEqual(records[0]['scales'],[2,3])
        self.assertEqual(rows['AllScale'].tolist(),[[0,1],[1,0]])

    def test_serialization(self):
        with tempfile.TemporaryDirectory()as d:
            p=Path(d)
            np.savez(p/'toy.npz',x=[1])
            seal(p,{'version':1})
            self.assertEqual(checkseal(p),{'version':1})
            np.savez(p/'toy.npz',x=[2])
            with self.assertRaises(RuntimeError):checkseal(p)

    def test_ids(self):
        for t in TASK:
            a=splits(t);self.assertEqual(len(a['ids']),len(labels(t)))
            self.assertTrue((np.unique(a['sy'],return_counts=True)[1]==5).all())
        self.assertEqual(len(set(sum(BANKS,[]))),30)

    def test_prediction_universe(self):
        for t in STAGES:
            for b,seeds in enumerate(BANKS):
                bank=get_bank(t,b,DATA/'banks')
                for arm in ARMS:
                    for seed in seeds:
                        x=load(DATA/'predictions'/predname(t,b,arm,seed))
                        np.testing.assert_array_equal(canon(x['P']),bank[arm,seed])
                        check_columns(x,TASK[t]['k'])

    def test_feature_order(self):
        t='cub2'
        with tempfile.TemporaryDirectory()as temp:
            z=splits(t)
            z['ids']=z['ids'][::-1]
            np.savez(Path(temp)/(t+'.npz'),**z,x=[0],sx=[0])
            with self.assertRaises(AssertionError):features(t,Path(temp),True)

if __name__=='__main__':unittest.main()
