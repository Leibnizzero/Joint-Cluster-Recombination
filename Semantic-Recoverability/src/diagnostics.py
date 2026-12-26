"""Eq. 52 and diagnostic certificates. Uses labels after prediction only."""
from . import joint as j,metrics as ev
from .io_utils import DATA, TASK, STAGES, ARMS, BANKS, predname, load, rows, write_rows, features
from .evaluate import labels,THEORY
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import csr_matrix,vstack
from threadpoolctl import threadpool_limits
import numpy as np

def minswap(C,H,k,r,start,end):
    # Smallest number of current columns that must exit to strictly improve PRIMARY value.
    r=r.astype(int);v=r[start].sum()
    if r[end].sum()==v:return 0
    assert r[end].sum()>v
    co=np.zeros(len(r));co[start]=1.
    M=vstack([csr_matrix(C),csr_matrix(H),csr_matrix(np.ones((1,len(r)))),csr_matrix(r.reshape(1,-1))])
    rhs=np.r_[np.ones(C.shape[0]+H.shape[0]),k]
    sol=milp(-co,bounds=Bounds(0,1),integrality=np.ones(len(r)),
        constraints=LinearConstraint(M,np.r_[rhs,v+1],np.r_[rhs,np.inf]),options={'mip_rel_gap':0.,'time_limit':15})
    if sol.status!=0:return -1
    idx=np.where(sol.x>.5)[0];assert j.valid(C,H,k,idx) and r[idx].sum()>v
    m=k-len(np.intersect1d(idx,start))
    assert m>3
    return m

def case(path,x,ids,y,k):
    with np.load(path)as f:
        assert np.array_equal(ids,f['ids'])
        C=f['C'].astype(int);H=f['H'].astype(int);w=f['w'];inv=f['inv'];base=f['base']
        a=f['sel_AllScale'];b=f['sel_Move3'];r=f['cost']//(len(ids)+1)
        full=f['AllScale'].astype(int);near=f['Move3'].astype(int);old=f['KMU'].astype(int)
    count=minswap(C,H,k,r,b,a)
    sums,O=j.parts(x,inv,w,k);M=O[0].sum()
    S=j.system(C,w,O,base)
    assert np.array_equal(r,w@S['r'])
    I=np.argsort(-(sums@x.T),axis=1,kind='stable')[:,:M]
    nr=np.stack([np.bincount(y[row],minlength=k+1)for row in I])
    err=M+np.bincount(y,minlength=k+1)[y]-2*nr[inv,y]
    def check(z,index):
        rad=S['r'][np.arange(len(w)),index[C[:,index].argmax(1)]][inv]
        good=(rad>err)&(y<k)
        J=ev.represented(ev.counts(y,z,k))
        assert J[y[good],z[good]].all() and good.sum()<=ev.match(y,z,k)[1]
        return good,np.bincount(y[good],minlength=k+1)[:-1]>0,J[:-1].any(1)
    u,_,before=check(old,base);v,c,after=check(full,a)
    return dict(case=path.stem[3:],primary_gap=int(r[a].sum()-r[b].sum()),min_replaced=count,
        full_changed=k-len(np.intersect1d(a,b)),correct_difference=ev.match(y,full,k)[1]-ev.match(y,near,k)[1],
        N=int((y<k).sum()),before_cert=u.sum(),after_cert=v.sum(),cert_classes=c.sum(),old_reps=before.sum(),
        kept=(before&after).sum(),added=(~before&after).sum(),added_cert=(~before&c).sum())


def scope(out,folder):
    expected={a['case']:a for a in rows(THEORY/'local_vs_global.csv')}
    results=[]
    with threadpool_limits(1):
        for t in STAGES:
            z=features(t,folder)
            y=labels(t)
            for arm in ARMS:
                for seed in BANKS[0]:
                    r=case(DATA/'predictions'/predname(t,0,arm,seed),z['x'],z['ids'],y,TASK[t]['k'])
                    results.append(r)
                    print(r['case'],r['primary_gap'],r['min_replaced'],flush=True)
    write_rows(out/'scope.csv',results)
    for r in results:
        for key,value in r.items():
            assert expected[r['case']][key]==str(value),(r['case'],key,value)
    print('Verified local vs global on',len(results),'outputs.')


def plot(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from collections import defaultdict
    from matplotlib.ticker import MaxNLocator
    curves=defaultdict(list)
    blue,orange='#116491','#c7440b'
    fig,axes=plt.subplots(2,2,figsize=(10.6,7.4),layout='constrained')
    def trace(ax,pts,alt,alpha,lw):
        q,l,u=np.array(pts).T
        clr=orange if alt else blue
        ax.plot(q,l,'--' if alt else '-',color=clr,alpha=alpha,lw=lw)
        ax.scatter(q[l==u],l[l==u],s=3,color=clr,alpha=alpha)
        ax.vlines(q[l!=u],l[l!=u],u[l!=u],color=clr,lw=0.9)
    for r in rows(THEORY/'frontier.csv'):
        curves[r['uid']].append((int(r['target']),100*int(r['lower'])/int(r['n']),100*int(r['upper'])/int(r['n'])))
    for r in rows(THEORY/'unique.csv'):
        group=int(r['task'].startswith('cub'))
        trace(axes[0,group],[(int(r['j0']),0,0)]+sorted(curves[r['uid']]),r['block']=='dino',0.42,0.62)
    aircraft=rows(THEORY/'aircraft_cost_intervals.csv')
    for uid in sorted(set(r['uid'] for r in aircraft)):
        group=sorted((r for r in aircraft if r['uid']==uid),key=lambda r:int(r['q']))
        a=group[0]
        trace(axes[1,0],[(int(a['j0']),0,0)]+[(int(r['q']),100*int(r['full_lb'])/1998,
            100*int(r['full_ub'])/1998) for r in group],a['method']=='TSNE2',0.85,1)
        if a['method']=='OmniAdapt' and a['seed']=='43':
            for mode,col,offset,style in [('full',blue,-.08,'o-'),('positive',orange,.08,'s--')]:
                q,l,u=np.array([(int(r['q']),int(r[mode+'_lb']),int(r[mode+'_ub']))for r in group if 10<=int(r['q'])<=16]).T
                ax=axes[1,1]
                ax.plot(q,np.where(l==u,l,np.nan),style,color=col,ms=4)
                ax.errorbar(q[u!=l]+offset,(l+u)[u!=l]/2,yerr=(u-l)[u!=l]/2,fmt='none',capsize=2,color=col)
                y=l[q==14][0]
                ax.annotate(str(y),(14,y),xytext=(0,6 if mode=='full' else -13),textcoords='offset points',ha='center',color=col)
    for i,ax in enumerate(axes.flat):
        title=['CIFAR-100','CUB-200-2011','FGVC-Aircraft','FGVC-Aircraft, Omni seed 43'][i]
        ax.set_title('abcd'[i]+'    '+title,loc='left',fontweight='bold',pad=26)
        ax.spines[['right','top']].set_visible(False)
        ax.grid(axis='y',alpha=.19)
        ax.set_xlabel('Required class coverage q')
        ax.set_ylabel('Reassigned images (%)' if i<3 else 'Reassigned images (count)')
        if i<3:ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.axhline(5 if i<3 else 99,c='black',ls=':',lw=1.25)
        labs=['Historical','DINOv2 direct'] if i<2 else (['Omni adapted','2-D'] if i==2 else ['Full','Positive demand'])
        ax.legend([Line2D([0],[0],color=blue),Line2D([0],[0],color=orange,ls='--')],labs,
                  frameon=False,ncol=2,loc='lower left',bbox_to_anchor=(0,1),borderaxespad=0,fontsize=9)
    for ext in ['pdf','png']:fig.savefig(out/('figure1.'+ext),dpi=220)
    plt.close(fig)
