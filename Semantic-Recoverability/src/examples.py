import numpy as np


def example(b):
    p=2*b;k=1+3*b
    a=np.zeros((k+1,k),dtype=int)
    a[0,0]=4*b+1
    for j in range(1,k):
        a[j,j]=2
        if j<=p:a[j,0]=2
        else:a[0,j]=2
    assert a.sum()==16*b+1
    return a
