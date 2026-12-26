import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans, AgglomerativeClustering, SpectralClustering


def canonical(z):
    _,j,i=np.unique(z,return_index=True,return_inverse=True)
    return np.argsort(np.argsort(j))[i.ravel()]

def get_methods(k,n):
    for s in [0,17,43,71,101]:
        yield 'kmeans',s,KMeans(n_clusters=k,n_init=1,max_iter=300,random_state=s)
        yield 'mini',s,MiniBatchKMeans(n_clusters=k,n_init=1,batch_size=min(n,256),max_iter=300,random_state=s)
        yield 'spectral',s,SpectralClustering(n_clusters=k,n_init=1,affinity='nearest_neighbors',n_neighbors=min(n-1,15),assign_labels='kmeans',random_state=s,eigen_solver='arpack')
    yield 'ward',-1,AgglomerativeClustering(n_clusters=k,linkage='ward')
