"""Render the same central chart detail and compare fold-averaged diagnostics."""
from measure import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
ink='#152e43'
muted='#51687a'
grid='#d9e3ea'
pal=['#427396','#72549e','#be480e','#777777','#936922','#00816b']
labels=['200 steps','500 steps','1,000 steps','+ Plain','+ TV','+ TV and soft limit']
mpl.rcParams.update({'text.color':ink,'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted,
    'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':13,'axes.titleweight':'bold','axes.edgecolor':grid,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
    'xtick.major.size':0,'ytick.major.size':0,'svg.fonttype':'none','svg.hashsalt':'imaged-refinement'})
def fetch(a):
    im={}
    with ZipFile(a.source) as z:
        for f in a.folds:
            for name in NAMES:
                root=a.bright if name.startswith('bright') else a.work
                obj=get_obj(z,f,name,root)['object']
                im[(f,name)]=units(obj)
    return im
def draw(a):
    imgs=fetch(a)
    summary=pd.read_csv(a.out/'summary.csv',index_col='method')
    p=pd.read_csv(a.out/'edge_profiles.csv')
    single=len(a.folds)==1
    fig=plt.figure(figsize=(13.2,8.55),facecolor='white')
    fig.text(.039,.941,'Reducing bright halos while retaining fine detail',size=20,weight='bold')
    fig.text(.039,.894,'July resolution chart   /   Per-LED backgrounds   /   Ring 3 excluded   /   Example from fold 0, same display scale',color=muted,size=11.5)
    ids=[0,1,2,5]
    for x,j in enumerate(ids):
        ax=fig.add_axes([.036+x*.234,.523,.225,.309])
        im=imgs[0,NAMES[j]][8:628,150:770]
        ax.imshow(im,cmap='gray',vmin=0,vmax=1.7,interpolation='antialiased')
        ax.set_axis_off()
        ax.set_title(labels[j] if j!=5 else '1,000 + regularized refit',fontsize=11.7,pad=7,color=pal[j])
    left=fig.add_axes([.08,.158,.38,.267])
    right=fig.add_axes([.588,.158,.36,.267])
    left.set_title('Brightness across a dark-to-light edge',loc='left',pad=14)
    left.axhline(1,c=muted,lw=1.1,ls=(0,(3,2)))
    for j in ids:
        q=p[p.method==NAMES[j]].groupby('offset').intensity.mean()
        left.plot(q.index*1.12/(2.7*4),q.values,lw=2.3,c=pal[j])
    left.set_xlim(-1.15,3.50)
    left.set_ylim(0,max(1.7,left.get_ylim()[1]+.04))
    left.set_xticks([-1,0,1,2,3])
    left.set_ylabel('Intensity / white mean',fontsize=10.5)
    left.set_xlabel('Distance from nominal edge (µm)',labelpad=6,fontsize=10.5)
    left.grid(axis='y',color=grid,lw=.7)
    left.set_axisbelow(True)
    left.tick_params(labelsize=10,pad=6)
    right.set_title('Outer-ring prediction at the finest bars',loc='left',pad=14)
    keys=[0,1,2,3,4,5]
    vals=1000*summary.loc[[NAMES[k] for k in keys],'outer_g9_loss'].values
    yy=[0,1,2,3.4,4.4,5.4]
    right.barh(yy,vals,color=[pal[k] for k in keys],height=.64)
    right.set_yticks(yy,[labels[k] for k in keys])
    right.set_axisbelow(True)
    right.set_ylim(6,-.6)
    right.set_xlim(0,max(vals)*1.16)
    right.grid(axis='x',color=grid,linewidth=.8)
    right.tick_params(labelsize=10.2,pad=6)
    for y,v in zip(yy,vals):
        right.text(v+.006,y,f'{v:.3f}',va='center',ha='left',fontsize=10)
    right.set_xlabel('Held-out amplitude MSE × 1,000  ·  lower is better',labelpad=6,fontsize=10.5)
    fig.text(.039,.06,'The curves average three exterior edges across four folds. The dashed line marks the white reference. Bars use 108 withheld views from rings 4–6.',size=10.25,color=muted)
    fig.text(.039,.029,'Each refit starts at 1,000 and takes 48 more object updates. The last adds a soft brightness limit to total variation (TV). All fits share one chart.',size=10.25,color=muted)
    dst=a.out.parent
    fig.savefig(dst/'refinement.png',dpi=185)
    fig.savefig(dst/'refinement.svg',metadata={'Date':None})
    plt.close(fig)
    if not single:
        fig=plt.figure(figsize=(13.4,10.9))
        fig.text(.036,.955,'What changes across the four training splits?',fontsize=20,weight='bold')
        fig.text(.036,.919,'Each panel uses the same intensity range, from 0 to 1.7 times its white reference. Rows show folds 0 to 3, top to bottom.',fontsize=11,color=muted)
        for f in a.folds:
            for i,j in enumerate([0,1,2,4,5]):
                ax=fig.add_axes([.035+i*.187,.647-.207*f,.18,.20])
                ax.imshow(imgs[f,NAMES[j]][8:628,150:770],vmin=0,vmax=1.7,cmap='gray',interpolation='antialiased')
                ax.set_axis_off()
                if f==0:ax.set_title(labels[j] if j<4 else '1,000 '+labels[j],fontsize=11.5,color=pal[j],pad=10)
        fig.savefig(dst/'all-folds.png',dpi=180)
        plt.close(fig)

if __name__=='__main__':draw(parse())
