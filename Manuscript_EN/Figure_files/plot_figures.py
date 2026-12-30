import sys, math, csv, collections
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyBboxPatch,FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib import font_manager as fm

work=Path(__file__).parent
figs=work/'redrawn'/'vector';figs.mkdir(parents=True,exist_ok=True)
data=work.parent/'verification'/'curves'
mpl.rcParams.update({'font.family':'Arial','pdf.fonttype':42,'svg.fonttype':'none','font.size':8.6,'text.color':'#182631','axes.labelcolor':'#182631','axes.edgecolor':'#384952','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'xtick.labelsize':8,'ytick.labelsize':8,'xtick.major.size':2.5,'ytick.major.size':2.5,'mathtext.fontset':'stixsans'})
ink,teal,blue,orange,grey='#162b3d','#08796e','#255c91','#b44a13','#506477'
def surface(h):
 global fig,ax
 fig=plt.figure(figsize=(6.388888889,h/72));ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,460),ylim=(h,0));ax.axis('off')
def txt(x,y,s,f=9,c=ink,b=False,ha='left'):
 ax.text(x,y,s,fontsize=f,color=c,ha=ha,va='center',weight='bold' if b else 'normal',linespacing=1.18)
def box(x,y,w,h,fc='#f1f6f9',edge='none',r=2):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',fc=fc,ec=edge,lw=.65))
def arrow(x,y,u,v,c=grey):
 ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',mutation_scale=8,lw=.9,color=c,shrinkA=.2,shrinkB=.2))
def save(n):
 fig.canvas.draw()
 fig.savefig(figs/f'figure{n}.pdf',metadata={'Title':f'Figure {n}','Creator':'Matplotlib'})
 extra=figs.parent/'artwork'; extra.mkdir(exist_ok=True)
 fig.savefig(extra/f'figure{n}.svg',format='svg')
 fig.savefig(extra/f'figure{n}.tiff',dpi=600,format='tiff',pil_kwargs={'compression':'tiff_lzw'})
 
 
 plt.close(fig)
surface(135)
for x,s,m,co in [(8,'Focal species','o',teal),(126,'Original background','s',blue),(292,'Incoming background','D',orange)]:
 ax.scatter(x,9,marker=m,s=32,color=co);txt(x+10,9,s,9)
for k,(y,t,frac,rep,c) in enumerate([(47,'Original cluster','20 / 30','Represented',teal),(104,'Successor','20 / 43','Not represented',orange)]):
 box(1,y-23,458,46,'#f4f7f9')
 txt(8,y-7,t,9,ink,True);txt(8,y+8,'30 images' if k==0 else '43 images',8.6,grey)
 for i in range(30+13*k):
  ax.scatter(108+(i//3)*15.35,y+((i%3)-1)*12,marker='o' if i<20 else 's' if i<30 else 'D',s=39 if i<30 else 31,color=teal if i<20 else blue if i<30 else orange)
 txt(402,y-7,frac,11,c,True,'center');txt(402,y+8,rep,8.8,c,True,'center')
arrow(179,65,179,86);txt(189,75,'All 30 stay',8.3,grey);txt(291,75,'+13',8.6,orange,True)
save(1)
surface(246)
for x,t in [(4,'1   Partition library'),(178,'2   Joint selection'),(335,'3   Output')]:txt(x,10,t,10,ink,True)
pal=['#347298','#38a292','#e4aa52']
for a,s in enumerate(['000011112222','000111122220','000011112222','000211102221','000011112222']):
 for i,n in enumerate(s):
  ax.add_patch(Rectangle((6+i*11.45,26+a*10.5),10.8,9.85,fc=pal[int(n)],ec='none'))
for i,(k,cnt,name) in enumerate([(0,3,'A'),(3,1,'B'),(4,3,'C'),(7,1,'D'),(8,3,'E'),(11,1,'F')]):
 x=6+k*11.45;wi=cnt*11.45
 ax.plot([x+1,x+1,x+wi-1,x+wi-1],[81,84,84,81],lw=.7,color=grey)
 txt(x+wi/2,92,name,8.5,grey,True,'center')
txt(75,108,'Six indivisible units',8.8,ink,True,'center')
box(5,122,138,31,'#edf3f7');txt(74,130,'Reference partition',8.3,grey,False,'center');txt(74,144,'AB      CD      EF',9,blue,True,'center')
arrow(148,55,171,55);arrow(147,138,171,138)
for y,tt,sub,fc,col in [(25,'Candidate clusters','Splits and merges','#edf3f7',blue),(72,'Neighborhood support','Scores and successors','#e4f3ef',teal),(119,'Exact cover','Select K = 3 clusters','#fff2e5',orange)]:
 box(176,y,132,34,fc);txt(242,y+10,tt,9,col,True,'center');txt(242,y+24,sub,8.3,ink,False,'center')
 if y<119:arrow(242,y+35,242,y+46)
arrow(310,136,330,136)
for j,a in enumerate('ABCDEF'):txt(362+j*16,30,a,8,grey,True,'center')
for i,cl in enumerate(['AF','BC','DE']):
 y=51+23*i;txt(334,y,cl,8.7,ink,True)
 for j,a in enumerate('ABCDEF'):
  box(355+j*16,y-7,14,14,pal[i] if a in cl else '#e5edf1',r=1)
box(334,119,123,34,'#edf3f7');txt(395,129,'Every unit assigned',8.5,ink,False,'center');txt(395,143,'exactly once',9,blue,True,'center')
ax.plot([4,456],[168,168],ls=(0,(4,3)),color=grey,lw=.7)
txt(5,181,'Offline analysis after predictions are fixed',9.4,ink,True)
for x,wi,s in [(4,140,'Reference labels and\nfixed partitions'),(167,125,'Class demand and\nshared supply'),(316,140,'Attainable coverage and\nminimum cost')]:
 box(x,193,wi,44,'#f4f6f8','#b4c4cc');txt(x+wi/2,215,s,8.8,ink,False,'center')
arrow(146,215,164,215);arrow(295,215,313,215)
save(2)
def load(name):
 with (data/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
u=load('unique');fr=load('frontier');air=load('aircraft_cost_intervals')
fig,axs=plt.subplots(2,2,figsize=(6.388888889,363/72))
fig.subplots_adjust(left=.090,right=.976,top=.922,bottom=.09,wspace=.245,hspace=.49)
for i,(ax,t) in enumerate(zip(axs.flat,['CIFAR-100','CUB-200-2011','FGVC-Aircraft','Aircraft, Omni seed 43'])):
 ax.set_title('('+chr(97+i)+')  '+t,loc='left',fontsize=9.2,weight='bold',pad=8)
 ax.set_xlabel('Target coverage (classes)',fontsize=8.4,labelpad=1)
 ax.set_ylabel('Cost (% of pool)' if i<3 else 'Cost (images)',fontsize=8.4,labelpad=2)
 ax.grid(False)
 ax.axhline(5 if i<3 else 99,color='#273b4a',lw=.86,ls=(0,(4,2.5)),zorder=3)
 ax.xaxis.set_major_locator(MaxNLocator(5,integer=True)); ax.yaxis.set_major_locator(MaxNLocator(5,integer=True))
 def tr(pts,co,alpha=.8,lw=.76,shift=0):
  pts=sorted(pts);xx=[j[0]+shift for j in pts]
  ax.plot(xx,[j[1] for j in pts],lw=lw,color=co,alpha=alpha)
  exact=[(z,b) for z,(_,b,e) in zip(xx,pts) if e==b]
  if exact:ax.scatter(*zip(*exact),s=3 if i<3 else 11,color=co,alpha=alpha,linewidths=0,zorder=4)
  for z,(_,b,e) in zip(xx,pts):
   if e>b:ax.vlines(z,b,e,color=co,alpha=.88,lw=1.0,zorder=5)
 if i<2:
  for row in u:
   if not row['task'].startswith(['cifar','cub'][i]):continue
   pts=[(int(row['j0']),0,0)]+[(int(a['target']),100*float(a['lower'])/int(a['n']),100*float(a['upper'])/int(a['n'])) for a in fr if a['uid']==row['uid']]
   tr(pts,teal if row['block']=='dino' else blue,.45,.55)
  legends=['Archived models','Direct DINOv2'];cs=[blue,teal]
 elif i==2:
  for id in sorted(set(a['uid'] for a in air)):
   rows=[a for a in air if a['uid']==id]
   tr([(int(rows[0]['j0']),0,0)]+[(int(a['q']),float(a['full_lb'])/19.98,float(a['full_ub'])/19.98) for a in rows],blue if rows[0]['method']=='OmniAdapt' else teal)
  legends=['Omni','2D'];cs=[blue,teal]
 else:
  for prefix,co,shift in [('full',blue,-.07),('positive',orange,.07)]:
   tr([(int(a['q']),float(a[prefix+'_lb']),float(a[prefix+'_ub'])) for a in air if a['seed']=='43' and a['method']=='OmniAdapt' and 10<=int(a['q'])<=16],co,1,1.1,shift)
  legends=['Full','Pairs + positive total'];cs=[blue,orange]
  ax.set_xticks(range(10,17))
  ax.annotate('102',(13.93,102),xytext=(-16,6),textcoords='offset points',fontsize=8.3,color=blue,weight='bold')
  ax.annotate('92',(14.07,92),xytext=(4,-11),textcoords='offset points',fontsize=8.3,color=orange,weight='bold')
 if i<3:ax.set_ylim(bottom=-1)
 ax.legend([Line2D([0],[0],color=z,lw=1.6) for z in cs],legends,fontsize=7.6,frameon=False,loc='upper left',borderaxespad=.1,handlelength=1.3)
def require_matplotlib_panel_alignment(fig, tolerance_pt=0.5):
    fig.canvas.draw()
    axes = fig.get_axes()
    if len(axes) != 4:
        raise ValueError('Expected the four panels of Figure 3')
    boxes = [a.get_window_extent() for a in axes]
    tolerance = tolerance_pt * fig.dpi / 72
    for i, j in ((0, 1), (2, 3)):
        if max(abs(boxes[i].y0 - boxes[j].y0), abs(boxes[i].y1 - boxes[j].y1)) > tolerance:
            raise ValueError('Unaligned row in Figure 3')
    for i, j in ((0, 2), (1, 3)):
        if max(abs(boxes[i].x0 - boxes[j].x0), abs(boxes[i].x1 - boxes[j].x1)) > tolerance:
            raise ValueError('Unaligned column in Figure 3')
require_matplotlib_panel_alignment(fig)
save(3)
