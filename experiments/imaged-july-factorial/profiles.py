"""Paired profile comparisons and the opposite-LED diagnostic."""
from plots import *
from matplotlib.ticker import FixedLocator
def profile_plot(n,ks,name):
    b=pd.read_csv(T/'bar_profiles.csv')
    e=pd.read_csv(T/'profiles.csv')
    b=b[(b.step==n)&(b.fold.isin(ks))]
    e=e[(e.step==n)&(e.fold.isin(ks))]
    u=np.arange(-125,126)/100
    enames=[str(x) for x in GRID];bnames=[str(i) for i in range(len(u))]
    tab={}
    for arm in order+['Old']:
        tab[arm]=[e[e.arm==arm][enames].mean().values]
        for orient in 'XY':tab[arm].append(b[(b.arm==arm)&(b.feature=='9.3 '+orient)][bnames].mean().values)
    f=plt.figure(figsize=(12.8,9.2))
    f.text(.035,.969,'What changes when one component is removed?',size=18,weight='bold',va='top')
    f.text(.035,.916,f'July   /   {n:,} updates   /   Mean intensity across {len(ks)} angular splits   /   All three in blue, one component removed in orange',color=muted,size=10.7)
    for j,t in enumerate(['Mean edge','9.3 vertical bars','9.3 horizontal bars']):
        f.text(.184+.279*j,.856,t,size=12,weight='bold')
    for i,(arm,title) in enumerate([('AS','Free gains'),('GS','No explicit\nalignment'),('GA','Point source')]):
        y=.640-.245*i
        f.text(.035,y+.121,title,weight='bold',size=11.8,color=red)
        f.text(.035,y+.083,'vs. all three',size=10.7,color=blue)
        for j in range(3):
            a=f.add_axes([.184+.279*j,y,.235,.19])
            x=GRID if j==0 else u
            a.grid(axis='y')
            a.axhline(1,c=gray,lw=1.,ls='--')
            if j:
                for center in [-1,0,1]:
                    a.axvspan(center-.25,center+.25,color='#eff3f5',zorder=-4)
                a.set_xticks([-1,-.5,0,.5,1],['Bar','Gap','Bar','Gap','Bar'])
                a.set(xlim=(-1.25,1.25))
            else:
                a.set_xticks([-20,-10,0,10,20,30])
                a.axvline(0,color=gray,lw=1,ls=':')
                a.set(xlim=(-19,33))
            for key,col in [(arm,red),('GAS',blue)]:
                a.plot(x,tab[key][j],color=col,lw=2.15)
            if i<2:a.tick_params(labelbottom=False)
            elif not j:a.set_xlabel('Object pixels from the edge')
            a.set_ylim(0,max(1.5,np.ceil(max(np.max(tab[t][j]) for t in ['AS','GS','GA','GAS'])*4)/4+.05))
            a.yaxis.set_major_locator(FixedLocator(np.arange(0,a.get_ylim()[1],.5)))
            a.tick_params(labelsize=9)
    f.text(.035,.041,'White is 1. Shading marks the expected dark bars in the fixed bright-field registration. The edge curves average three strips before plotting.',size=10,color=muted)
    save(f,name)
def pair_plot(ks,name):
    d=pd.read_csv(T/'opposite.csv')
    d=d[d.fold.isin(ks)]
    f=plt.figure(figsize=(12.6,6.3))
    title='Both LEDs withheld in split 3' if 3 in ks else 'Both LEDs used in fitting'
    head(f,'Does the model predict which opposite LED is brighter?',f'July   /   Ring 4   /   LED 15 divided by LED 03   /   1,000 updates   /   {title}')
    rr=(['Old']+order)[::-1]
    for i,(score,title,target) in enumerate([('raw_mean_ratio','Brightness before gain and background',d.obs_mean_ratio.mean()),('raw_sd_ratio','Spatial contrast before gain',d.obs_sd_ratio.mean())]):
        x=.174+.410*i
        f.text(x,.789,title,size=11.0,weight='bold')
        a=f.add_axes([x,.20,.37,.56])
        a.set_xscale('log')
        a.axvspan(.07,1,color='#fbf1ee')
        a.set_ylim(-.6,len(rr)-.4)
        a.set_yticks(range(len(rr)))
        if not i:a.set_yticklabels([labels[v] for v in rr],size=10.)
        else:a.set_yticklabels([])
        tick=[.1,.25,.5,1,2,5,10]
        a.xaxis.set_major_locator(FixedLocator(tick))
        a.set_xticklabels([str(j)+'×' for j in tick])
        a.tick_params(which='minor',bottom=False)
        a.axvline(1,color=gray,lw=1.2)
        a.axvline(target,color=teal,ls='--',lw=1.4)
        a.set_xlim(.087,max(12,d[score].max()*1.56))
        for y,t in enumerate(rr):
            v=d[d.arm==t][score]
            if len(v)==0:continue
            color=blue if v.mean()>1 else red
            a.hlines(y,v.min(),v.max(),color=color,lw=1.1)
            a.scatter(v.mean(),y,c=color,s=46,zorder=3)
            a.annotate(f'{v.mean():.2f}',(v.mean(),y),xytext=(7,0),textcoords='offset points',va='center',size=9.25,color=color,weight='bold')
        a.set_xlabel(f'Measured ratio   {target:.2f}×',color=teal,weight='bold')
    f.text(.037,.048,'Shading marks a reversed prediction. Contrast is the pixel standard deviation, which is insensitive to a constant background.',color=muted,size=10.1)
    save(f,name)
if __name__=='__main__':
    ks=[k for k in range(4) if len(scores[(scores.step==1000)&(scores.fold==k)])==9]
    if ks:
        profile_plot(1000,ks,'profiles')
        profile_plot(200,ks,'early_profiles')
        pair_plot([3] if 3 in ks else ks,'opposite')
