import numpy as np
from PIL import Image
MEAN=np.array([.485,.456,.406],'f4')[:,None,None]
STD=np.array([.229,.224,.225],'f4')[:,None,None]


def preprocess(im):
    im=im.convert('RGB')
    u,v=im.size
    s=(256,int(v*256/u)) if u<=v else (int(u*256/v),256)
    im=im.resize(s,Image.Resampling.BICUBIC)
    a,b=[round((d-224)/2.)for d in s]
    return (np.asarray(im.crop((a,b,a+224,b+224)),np.float32).transpose(2,0,1)/255.-MEAN)/STD
