"""Figures for constraint tests."""
from measure import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
ink='#142e44';muted='#4a6274';grid='#dce6ec'
blue='#205985';teal='#00776d';red='#be4524';purple='#7950a0'
Colors={'SN':red,'paired':teal,'geometry':blue,'rigid':purple}
labels={'SN':'Free gains','paired':'Ring constraint','geometry':'Geometry only','rigid':'Fixed LED ratios'}
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':muted,'xtick.color':muted,
    'ytick.color':muted,'font.size':10,'axes.titlesize':12,'axes.titleweight':'bold','axes.titlecolor':ink,
    'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,'axes.spines.bottom':False,
    'xtick.major.size':0,'ytick.major.size':0,'xtick.major.pad':6,'ytick.major.pad':5,'axes.labelpad':7,
    'axes.axisbelow':True,'lines.solid_capstyle':'round','svg.fonttype':'none'})
def head(f,title,subtitle):
    f.text(.048,.963,title,weight='bold',size=18,va='top')
    f.text(.048,.905,subtitle,size=10.6,color=muted,va='top')
def save(f,n):
    f.savefig(D/(n+'.png'),dpi=170,facecolor='white')
    f.savefig(D/(n+'.svg'),facecolor='white')
    plt.close(f)
def legend(f,arms,top=.87):
    f.legend(handles=[Line2D([],[],lw=2.7,color=Colors[arm],label=labels[arm]) for arm in arms],
             bbox_to_anchor=(.042,top),loc='upper left',ncol=len(arms),handlelength=2.1,columnspacing=2.1,frameon=False)
def show(ax,im,limits=(0,1.75)):
    ax.imshow(im,cmap='gray',vmin=limits[0],vmax=limits[1],origin='upper',interpolation='nearest')
    ax.axis('off')
def style(ax,title):
    ax.set_title(title,loc='left',pad=10);ax.grid(axis='y',color=grid,lw=.8)
def image(arm,n,folds):
    return np.mean([intensity(np.load(source(arm,k,n))['object']) for k in folds],axis=0)
def primary(n=1000):
    frames=pd.read_csv(T/'object.csv')
    curves=pd.read_csv(T/'profiles.csv')
    bars=pd.read_csv(T/'bars.csv').query('group==9 and registration=="bf" and shift==0 and scale==1')
    arms=['SN','paired']
    fields=[image(arm,n,range(4)) for arm in arms]
    f=plt.figure(figsize=(12,9.25))
    head(f,f'July reconstruction with the dark-field ring gains constrained',
          f'{n:,} updates   /   Four angular splits of one USAF chart   /   One intensity scale   /   Ring 3 excluded')
    for j,(arm,im) in enumerate(zip(arms,fields)):
        x=.047+.471*j
        data=frames[(frames.step==n)&(frames.arm==arm)]
        f.text(x,.835,labels[arm],color=Colors[arm],weight='bold',fontsize=14)
        f.text(x+.437,.835,f'{data.halo.mean():.1%} overshoot',ha='right',weight='bold',size=12,color=Colors[arm])
        ax=f.add_axes([x,.548,.262,.251])
        show(ax,im[445:646,452:708])
        ax2=f.add_axes([x+.27,.548,.17,.251])
        show(ax2,im[118:311,566:704])
        for a,cap in [(ax,'Group 8, element 1'),(ax2,'Group 9, elements 1–3')]:
            a.text(.5,-.06,cap,color=muted,size=9.7,ha='center',va='top',transform=a.transAxes)
    ax=f.add_axes([.074,.166,.408,.258])
    style(ax,'A   Bright rim across three outer edges')
    for arm in arms:
        c=curves[(curves.arm==arm)&(curves.step==n)].groupby(['fold','pixel']).intensity.mean().unstack(0)
        z=c.loc[-9:35]
        ax.fill_between(z.index,z.min(axis=1),z.max(axis=1),color=Colors[arm],lw=0,alpha=.11)
        ax.plot(z.index,z.mean(axis=1),color=Colors[arm],lw=2.3)
    ax.axhline(1,c=muted,ls='--',lw=1);ax.axvline(0,c=muted,ls=':',lw=1)
    ax.text(-8.6,1.046,'White',color=muted,size=9)
    ax.set(xlim=(-9,35),ylim=(0,1.95),yticks=[0,.5,1,1.5],xlabel='Object pixels from edge marker')
    ax=f.add_axes([.555,.166,.407,.258])
    style(ax,'B   Agreement with the six finest patterns')
    for j,arm in enumerate(arms):
        d=bars[(bars.arm==arm)&(bars.step==n)].pivot(index='feature',columns='fold',values='corr')
        x=np.arange(6)+(j-.5)*.34
        ax.bar(x,d.mean(axis=1),width=.3,color=Colors[arm],alpha=.93)
        for k in range(4):
            ax.scatter(x+(k-1.5)*.035,d[k],s=18,c=Colors[arm],edgecolors='white',lw=.55,zorder=4)
    ax.axhline(0,c=muted,lw=.9)
    ax.set(xticks=np.arange(6),xticklabels=d.index.str.replace(' ', '\n'),ylim=(-1.05,1.05),yticks=[-1,-.5,0,.5,1])
    f.text(.76,.092,'Profile correlation at fixed bar positions',ha='center',color=muted)
    f.text(.048,.048,'Crops and lines show split means. Bands span the four splits. Dots show individual splits. X and Y indicate vertical and horizontal bars.',color=muted,size=9.75)
    f.text(.048,.023,'Overshoot is measured on each strip before averaging. A negative correlation means the light and dark stripes tend to be reversed.',color=muted,size=9.75)
    save(f,'comparison')
def details(n=1000):
    curves=pd.read_csv(T/'bar_profiles.csv')
    f,axes=plt.subplots(2,3,figsize=(12,7.1))
    f.subplots_adjust(left=.072,bottom=.13,right=.976,top=.727,wspace=.19,hspace=.46)
    head(f,'Are the bright gaps between the right bars?',f'Group 9 at {n:,} updates   /   Shading marks the expected dark bars from the bright-field registration')
    legend(f,['SN','paired'])
    order=[f'9.{j} {axis}' for axis in 'XY' for j in (1,2,3)]
    for a,key in zip(axes.flat,order):
        style(a,key+'   '+('Vertical' if key.endswith('X') else 'Horizontal'))
        for p in (-1,0,1):a.axvspan(p-.25,p+.25,color='#e7edf1',lw=0,zorder=-1)
        a.axhline(1,c=muted,ls=':',lw=.9)
        for arm in ['SN','paired']:
            d=curves[(curves.feature==key)&(curves.step==n)&(curves.arm==arm)].pivot(index='period',columns='fold',values='intensity')
            a.plot(d.index,d.mean(axis=1),color=Colors[arm],lw=2.3)
        a.set(xticks=[-1,-.5,0,.5,1],xlim=(-1.25,1.25),ylim=(0,2.35),yticks=[0,.5,1,1.5,2])
    for ax in axes[:,0]:ax.set_ylabel('Intensity / white')
    f.text(.52,.051,'Distance from the middle bar in units of one period',ha='center',color=muted)
    save(f,'profiles')
def diagnostics():
    s=pd.read_csv(T/'object.csv')
    v=pd.read_csv(T/'led_summary.csv')
    f,a=plt.subplots(2,2,figsize=(12,8.55))
    f.subplots_adjust(left=.075,bottom=.118,right=.967,top=.764,wspace=.21,hspace=.465)
    head(f,'What changed when the ring gains were constrained?',
         'July USAF target   /   Geometric mean per ring relative to bright-field   /   All comparisons use four splits')
    legend(f,['SN','paired'])
    for ax,col,name in [(a[0,0],'gm6','A   Ring 6 relative gain'),(a[0,1],'halo','B   Mean halo above white'),(a[1,0],'band_rms','C   Field RMS at 40–60 cycles per image')]:
        style(ax,name)
        for arm in ['SN','paired']:
            d=s[s.arm==arm].pivot(index='step',columns='fold',values=col)
            ax.plot(d.index,d,c=Colors[arm],lw=.92,alpha=.25)
            ax.plot(d.index,d.mean(axis=1),color=Colors[arm],lw=2.6,marker='o',ms=5)
        ax.set(xticks=STEPS,xticklabels=['200','500','1,000'],xlabel='Updates',xlim=(150,1050))
        ax.set_ylim(bottom=0)
        if col=='halo':ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax=a[1,1]
    style(ax,'D   Change in held-out loss at 1,000 updates')
    d=v[(v.step==1000)&(v.arm=='paired')].set_index(['metric','subset'])
    names=[('mse','all'),('edge','all'),('mse','df'),('g9','df')]
    ticks=['All views','Edge regions','Dark-field','Fine bars\nDark-field']
    y=[d.loc[key,'change'] for key in names];c=[red if t>0 else teal for t in y]
    ax.bar(range(len(y)),y,width=.55,color=c)
    ax.axhline(0,c=muted,lw=.8)
    ax.set(xticks=range(len(y)),xticklabels=ticks)
    span=max(max(y),0)-min(min(y),0)
    ax.set_ylim(min(min(y),0)-span*.23,max(max(y),0)+span*.21)
    for j,t in enumerate(y):
        above=t>=0
        ax.text(j,t+span*(.035 if above else -.038),f'{t:+.2f}%',color=c[j],weight='bold',ha='center',va='bottom' if above else 'top')
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    f.text(.048,.028,'Thin lines show individual splits. In panel D, positive values mean a worse prediction. Gain and background were refit on separate pixels.',color=muted,size=9.7)
    save(f,'diagnostics')
def controls():
    f=plt.figure(figsize=(12,7.65))
    head(f,'How much does the calibration assumption matter?',
          'Sensitivity check on split 0   /   1,000 updates   /   Same intensity scale for every crop')
    s=pd.read_csv(T/'object.csv').query('fold==0 and step==1000').set_index('arm')
    for j,arm in enumerate(['SN','paired','geometry','rigid']):
        x=.046+j*.231
        a=f.add_axes([x,.516,.204,.292])
        show(a,image(arm,1000,[0])[453:644,458:704])
        a.set_title(labels[arm],color=Colors[arm],pad=12)
        b=f.add_axes([x,.185,.204,.309])
        show(b,image(arm,1000,[0])[121:310,568:701])
        f.text(x+.102,.118,f"{s.loc[arm,'halo']:.1%} overshoot",size=11.6,weight='bold',color=Colors[arm],ha='center')
    f.text(.048,.044,'Top row shows the coarse bars of group 8. Bottom row shows the three finest pairs of group 9. Each control used the same 97 LEDs.',color=muted)
    save(f,'controls')
if __name__=='__main__':
    import sys
    n=int(sys.argv[1]) if len(sys.argv)>1 else 1000
    primary(n);details(n)
    if n==1000:diagnostics();controls()
