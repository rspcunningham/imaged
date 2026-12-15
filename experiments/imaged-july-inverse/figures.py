from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np,pandas as pd,sys
D=Path(__file__).resolve().parent
T=pd.read_csv(D/'scores.csv').set_index(['method','step'])
W=np.s_[648:832,416:596]
colors={'network':'#29659B','network_gd':'#007966','original':'#B74723','network_adam':'#82619c','original_gd':'#947131'}
names={'network':'Network alone','network_gd':'Network + GD','original':'Original solver','network_adam':'Network + original solver','original_gd':'Original start + GD'}
main=['network','network_gd','original']
ink='#112F48'; muted='#4A6579'; grid='#DCE5ED'
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                     'axes.spines.bottom':False,'axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0,
                     'axes.labelcolor':muted,'text.color':ink,'xtick.color':muted,'ytick.color':muted,'font.size':10.5,
                     'lines.solid_capstyle':'round','axes.labelpad':7,'grid.color':grid})
def get(method,n):
    if method=='network':a=np.load(D/'network.npy').astype(float)
    else:a=abs(np.load(D/method/f'{n:04}.npz')['object'].astype(complex))
    return (a*a)/np.mean(a[W]**2)
def save(fig,key):
    fig.savefig(D/f'{key}.png',facecolor='white',dpi=195)
    fig.savefig(f'/tmp/july-net-{key}.png',facecolor='white',dpi=92)
    plt.close(fig)
def pic(fig,x,y,w,h,a,vmax=2.4):
    ax=fig.add_axes([x,y,w,h])
    ax.imshow(np.sqrt(a),interpolation='nearest',cmap='gray',vmin=0,vmax=vmax)
    ax.axis('off')
def head(fig,top,sub):
    fig.text(.033,.965,top,va='top',weight='bold',fontsize=18.5)
    fig.text(.033,.894,sub,va='top',color=muted,fontsize=10.6)
def compare(n=1000):
    fig=plt.figure(figsize=(12.55,8.1))
    head(fig,'July 28   /   White halos and the finest bars',
         f'97 real exposures   •   Ring 3 excluded   •   Frozen network   •   Both iterative fits use {n:,} updates   •   Angular split 0')
    for i,(y,label,small) in enumerate([(.642,'Edges','Group 8.1'),(.365,'Finest bars','Group 9.3')]):
        fig.text(.033,y,label,size=11.9,weight='bold')
        fig.text(.033,y-.033,small,size=10,color=muted)
    for j,label in enumerate(['Mean rim','9.3 gaps¹','9.3 gaps²']):
        fig.text(.033,.199-.048*j,label,color=muted,size=10.8)
    for i,key in enumerate(main):
        x=.148+i*.279
        w=.259
        im=get(key,n)
        a=T.loc[(key,0 if key=='network' else n)]
        c=colors[key]
        fig.text(x+w/2,.797,names[key],ha='center',size=13,color=c,weight='bold')
        pic(fig,x,.510,w,.264,im[460:622,452:697])
        pic(fig,x,.257,w,.223,im[251:309,588:698])
        for j,label in enumerate([f'{a.halo:.1%}',f'{int(a.fine_gaps)} / 4',f'{int(a.alternate_gaps)} / 4']):
            fig.text(x+w/2,.199-j*.048,label,color=c,weight='bold',size=12.7,ha='center')
    fig.text(.033,.055,'Matched crops. Displayed amplitude spans 0 to 2.4 times white. The rim measures excess intensity averaged across three edges.',size=9.9,color=muted)
    fig.text(.033,.024,'A gap must be brighter than both adjacent bars. The two counts use ¹ bright-field positions and ² earlier reconstruction positions.',size=9.9,color=muted)
    save(fig,'comparison' if n==1000 else f'comparison_{n}')
def groups(n=1000):
    fig=plt.figure(figsize=(12.2,8.38))
    head(fig,'Group 9   /   All three sizes, in both directions',
         'The same 97 exposures from July 28. Each row is a closer spacing. Bars are vertical on the left and horizontal on the right.')
    for j,r in enumerate(['9.1','9.2','9.3']):
        fig.text(.03,[.637,.406,.197][j],r,size=13,weight='bold')
    for i,key in enumerate(main):
        x=.083+i*.3
        im=get(key,n)
        c=colors[key]
        fig.text(x+.14,.802,names[key],ha='center',size=13,color=c,weight='bold')
        pic(fig,x,.072,.28,.699,im[121:317,568:709])
    fig.text(.033,.026,'Continuous crops. All use the same coordinates and brightness limits. Numbers printed beside the bars are part of the physical chart.',size=9.8,color=muted)
    save(fig,'group9')
def full(n=1000):
    fig=plt.figure(figsize=(14.1,6.2))
    head(fig,'The full reconstruction   /   July USAF chart',f'One pass for the network, {n:,} updates for each fit. The chart is shown on the same brightness scale across the three images.')
    for i,key in enumerate(main):
        x=.033+i*.316
        im=get(key,n)
        fig.text(x+.15,.776,names[key],ha='center',weight='bold',size=12.7,color=colors[key])
        pic(fig,x,.057,.30,.685,im)
    save(fig,'full')
if __name__=='__main__':
    for n in ([int(a) for a in sys.argv[1:]] or [200,500,1000]):
        compare(n)
        if n==1000:groups();full()
