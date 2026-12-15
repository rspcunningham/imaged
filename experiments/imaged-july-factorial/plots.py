"""Render paired crops and scores. Inputs are fitted complex fields and the exported tables."""
from metrics import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from matplotlib.patches import Rectangle
ink='#123049'; muted='#425f73'; red='#ba4627';teal='#007b6e';blue='#245f9b';purple='#715596';grid='#dce6eb'
colors=dict(Old='#90989d',B='#ab482d',G='#e27a31',A=teal,GA='#61a865',S=purple,GS='#c471aa',AS=blue,GAS='#489cc2')
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':muted,'ytick.color':muted,'xtick.color':muted,'font.size':10,
    'axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.left':False,'axes.spines.right':False,'axes.axisbelow':True,
    'xtick.major.size':0,'ytick.major.size':0,'xtick.major.pad':5,'ytick.major.pad':5,'axes.labelpad':7,'lines.solid_capstyle':'round',
    'grid.color':grid,'grid.linewidth':.8,'svg.fonttype':'none'})
def head(f,a,b):
    f.text(.037,.962,a,weight='bold',size=18,va='top')
    f.text(.037,.898,b,size=10.8,color=muted,va='top')
def save(f,name):
    f.savefig(D/f'{name}.png',dpi=188,facecolor='white')
    if len(sys.argv)>1:f.savefig(Path(sys.argv[1])/f'{name}.png',dpi=79)
    plt.close(f)
def image(arm,n,k):
    return intensity(np.load(D/f'fits/fold{k}'/arm/f'{n:04d}.npz')['object'])
def show(ax,im):
    ax.imshow(im,cmap='gray',vmin=0,vmax=1.75,interpolation='nearest',aspect='equal')
    ax.axis('off')
scores=pd.read_csv(T/'scores.csv')
order=['B','G','A','GA','S','GS','AS','GAS']
def contact(n,ks,name,ss=order):
    cols=len(ss)//2
    f=plt.figure(figsize=(13.6,8))
    a=scores[scores.fold.isin(ks)&(scores.step==n)]
    title='Mean of four angular splits' if len(ks)==4 else f'Angular split {ks[0]}'
    head(f,'July ablations     /     White halos and the finest bars',
         f'{n:,} updates    •    {title}    •    Same white reference region and intensity limits    •    Ring 3 excluded')
    for j,arm in enumerate(ss):
        x=.036+j%cols*(.945/cols)
        y=.812-j//cols*.361
        row=a[a.arm==arm]
        if len(row)!=len(ks):continue
        col=colors[arm]
        f.add_artist(Rectangle((x,y-.003),.006,.022,color=col))
        f.text(x+.012,y,labels[arm] if arm!='B' else 'Matched base',weight='bold',size=12.4)
        w=.219
        img=np.mean([image(arm,n,k) for k in ks],axis=0)
        # Identical physical pixel scales for both crops, with a little whitespace between.
        show(f.add_axes([x,y-.251,.119,.232]),img[430:658,452:697])
        show(f.add_axes([x+.124,y-.251,.095,.232]),img[106:334,542:738])
        h=row.halo.mean();gaps=row.fine_gaps.sum()
        f.text(x,y-.278,f'Rim  {h:.1%}',weight='bold',color=col,size=10.7)
        f.text(x+w,y-.278,f'9.3 gaps  {gaps}/{4*len(ks)}',ha='right',weight='bold',size=10.2)
        f.text(x,y-.308,f'All group 9 gaps   {row.gaps.sum()}/{12*len(ks)}',size=9.7,color=muted)
    f.text(.037,.077,'Left crop in each pair shows group 8.1. Right crop shows group 9.1, 9.2 and 9.3 from top to bottom. Scores use individual fits.',size=10,color=muted)
    f.text(.037,.039,'Gain uses six shared coefficients. Alignment adds tilt and curvature. Source averages four illumination directions with a learned radius.',size=10,color=muted)
    save(f,name)
def chart(n,ks,name):
    d=scores[(scores.step==n)&scores.fold.isin(ks)]
    f=plt.figure(figsize=(12.5,6.8))
    head(f,'Which changes improve the reconstruction?',f'July    /    {n:,} updates    /    Large dots are means, small dots show individual splits    /    Lower loss is better')
    rr=['Old']+order
    spec=[('halo','Peak above white','',.172,.161,red),('gaps','Group 9 gaps','',.375,.142,teal),('fine_gaps','9.3 gaps','',.557,.139,blue),('detail','Within-patch loss','',.745,.211,purple)]
    for h,(key,title,_,left,w,color) in enumerate(spec):
        a=f.add_axes([left,.196,w,.56])
        f.text(left,.793,title,weight='bold',size=11.6)
        a.set(ylim=(-.6,len(rr)-.4))
        a.set_yticks(np.arange(len(rr)))
        a.axhspan(len(rr)-1.5,len(rr)-.4,color='#f3f5f5',zorder=-2)
        if h==0:a.set_yticklabels([labels[arm] for arm in rr[::-1]],fontsize=10.4)
        else:a.set_yticklabels([])
        a.grid(axis='x')
        factor=1.e4 if key=='detail' else 1.
        avg=d[d.arm=='B'][key].mean()*factor
        if np.isfinite(avg):a.axvline(avg,color=gray,ls='--',lw=1.1)
        for y,arm in enumerate(rr[::-1]):
            v=d[d.arm==arm].sort_values('fold')[key].values*factor
            if len(v)==0:continue
            co=gray if arm=='Old' else color
            a.hlines(y,v.min(),v.max(),color=co,lw=1,alpha=.6)
            a.scatter(v,y+np.linspace(-.12,.12,len(v)),s=14,color=co,alpha=.62,zorder=3)
            a.scatter(v.mean(),y,s=68,edgecolor='white',lw=1,color=co,zorder=4)
        if key=='halo':
            a.xaxis.set_major_formatter(PercentFormatter(1,decimals=0));a.set_xlabel('Overshoot')
        elif key=='gaps':a.set_xlim(-.4,12.4);a.set_xticks([0,3,6,9,12]);a.set_xlabel('Out of 12')
        elif key=='fine_gaps':a.set_xlim(-.25,4.25);a.set_xticks(range(5));a.set_xlabel('Out of 4')
        else:a.set_xlabel('Dark-field group 9   × 10⁻⁴')
    f.text(.036,.075,'Dashed lines mark the matched base. Historical uses the July metadata. Every new run estimates ring locations and pupil size from training images.',color=muted,size=9.6)
    f.text(.036,.038,'A gap passes if it is brighter than both adjacent bars. The last panel tests spatial structure in withheld exposures after removing the mean residual.',color=muted,size=9.6)
    save(f,name)
gray='#8699a5'
def curves(ks,selected,name):
    f=plt.figure(figsize=(12.7,5.65))
    head(f,'Halo growth and fine detail during training','July   /   Curves average the same angular splits at every checkpoint. The gray dashed line shows the earlier ideal aperture calculation.')
    g=scores[scores.fold.isin(ks)].groupby(['arm','step']).mean(numeric_only=True)
    for i,(metric,title) in enumerate([('halo','Edge overshoot'),('periodic','Group 9 stripe fit'),('detail','Held-out spatial loss')]):
        a=f.add_axes([.07+i*.315,.232,.245,.485])
        f.text(.07+i*.315,.767,title,size=12,weight='bold')
        if i==0:a.axhline(.1635,color=gray,ls='--',lw=1.3)
        for arm in selected:
            if arm not in g.index.get_level_values(0):continue
            v=g.loc[arm,metric]
            a.plot(v.index,v*(10000 if i==2 else 1),lw=2.1,ms=5,marker='o',color=colors[arm])
        a.grid(axis='y')
        a.set_xticks([200,500,1000],['200','500','1,000'])
        a.set_xlabel('Updates')
        if i!=2:a.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        else:a.set_ylabel('Dark-field group 9  × 10⁻⁴')
    f.legend(handles=[Line2D([],[],color=colors[i],label=labels[i],lw=2.7) for i in selected],loc='upper left',bbox_to_anchor=(.033,.865),ncol=len(selected),frameon=False,handlelength=1.6,columnspacing=1.8)
    f.text(.037,.044,'Stripe fit measures the fraction of local intensity variance explained by parallel stripes at the expected pitch, allowing either phase. Lower loss is better.',color=muted,size=9.8)
    save(f,name)
if __name__=='__main__':
    ks=[k for k in range(4) if len(scores[(scores.step==1000)&(scores.fold==k)])==9]
    if ks:
        for step,tag in [(1000,'comparison'),(500,'middle'),(200,'early')]:contact(step,ks,tag)
        chart(1000,ks,'scores')
        curves(ks,order,'trajectory')
        for k in ks:contact(1000,[k],f'split{k}')
    else:
        contact(500,[0],'preview',['Old','S','AS','Old','GS','GAS'])
