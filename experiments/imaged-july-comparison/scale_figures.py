"""Render the edge measurements and frequency checks."""
from figures import (plt, np,pd,ROOT,T,style,figure,finish,show,Line2D,
    NAVY,MUTED,TEAL,ORANGE,SHORT,intensity,PALETTE,PercentFormatter)
from spatial import EDGE_NAMES, EDGES, UM_PER_FIELD
from matplotlib.patches import Rectangle
from matplotlib.colors import LogNorm
BLUE='#286299';VIOLET='#715397'
def profiles():
    df=pd.read_csv(T/'profiles.csv')
    f=figure(12,7.15,'What the average halo hides',
        'Fold 0 at 1,000 updates   /   Intensities relative to the same white-patch statistic   /   Orange marks the 14 rows used to find each peak')
    f.legend(handles=[Line2D([],[],color=PALETTE[a],label=SHORT[a],lw=2.6) for a in ['SN','DS']],
        loc='upper right',bbox_to_anchor=(.97,.982),ncol=2,frameon=False)
    for j,(a,b,y) in enumerate(EDGES):
        x=.065+.316*j;w=.262
        f.text(x,.848,['Solid square','Group 8, element 1','Group 8, element 6'][j],size=12,weight='bold')
        cx=(a+b)//2
        for i,arm in enumerate(['SN','DS']):
            ax=f.add_axes([x,.641-.171*i,w,.161])
            im=intensity(0,arm,1000)[y-53:y+35,cx-120:cx+120]
            show(ax,im)
            ax.add_patch(Rectangle((a-cx+120,53),b-a,14,fill=False,lw=1.15,ec='#ff9f3f'))
            ax.text(.028,.825,SHORT[arm],weight='bold',color='white',size=8.5,
                    bbox=dict(fc='#102735',alpha=.88,ec='none',pad=2.3),transform=ax.transAxes)
        ax=f.add_axes([x,.144,w,.26]);style(ax)
        ax.axhline(1.,lw=.95,ls='--',color='#8B9DAB')
        ax.axvline(0,lw=1,ls=':',color='#8B9DAB')
        values=[]
        for arm in ['SN','DS']:
            q=df[(df.fold==0)&(df.step==1000)&(df.arm==arm)&(df.edge==j)].sort_values('delta')
            v=q[q.delta.between(0,13)].intensity.max()-1
            ax.plot(q.delta,q.intensity,lw=2.1,c=PALETTE[arm])
            values.append(v)
        ax.set(xlim=(-15,35),ylim=(0,2.3),xticks=[-10,0,10,20,30],yticks=[0,.5,1,1.5,2],xlabel='Object pixels from edge')
        ax.set_title(f'{values[0]:.1%}  →  {values[1]:.1%} above white',fontsize=10.6,pad=6)
    f.text(.065,.026,'The images share a display range of 0–2 × white. The profiles use unclipped intensities and average only the marked strip width.',color=MUTED,size=9.5)
    finish(f,ROOT/'edges')
def frequency():
    strips=pd.read_csv(T/'profiles.csv')
    per=pd.read_csv(T/'periods.csv')
    patch=pd.read_csv(T/'white_power.csv')
    tbl=pd.read_csv(T/'contributions.csv')
    f=figure(12.1,8.35,'Which spatial scales grow around the edges?',
        'Original July solver   /   One image spans 896 object pixels, or 92.9 µm   /   One cycle across the image is 10.76 line pairs per mm')
    a=f.add_axes([.08,.591,.36,.249]);b=f.add_axes([.586,.591,.36,.249])
    c=f.add_axes([.08,.152,.36,.245]);d=f.add_axes([.586,.152,.36,.245])
    for ax in [a,b,c,d]:style(ax)
    a.set_title('A   The 200-update profile you flagged')
    u=strips[(strips.arm=='SN')&(strips.fold==0)&(strips.step==200)].groupby('delta').intensity.mean()
    a.axhline(1,lw=1,ls='--',c='#8396A1')
    a.axvline(0,lw=.95,ls=':',c='#8396A1')
    a.plot(u.index,u.values,c=ORANGE,lw=2.25)
    a.scatter([7,19],u.loc[[7,19]],s=25,color=ORANGE,zorder=5)
    a.scatter([16],u.loc[[16]],s=28,fc='white',ec=ORANGE,zorder=5)
    a.text(7,1.35,'Peak at 7',weight='bold',ha='center',size=9)
    a.annotate('Near tie at 16 and 19',xy=(18,.788),xytext=(4,.413),size=9.1,
               arrowprops={'arrowstyle':'-','color':MUTED,'lw':.8})
    a.set(xlim=(-15,35),ylim=(0,1.52),xlabel='Object pixels from the edge',ylabel='Intensity / white')
    b.set_title('B   Period versus bar pitch at 1,000 updates')
    sub=per[(per.arm=='SN')&(per.fold==-1)&(per.step==1000)&(per.sigma==1.5)&(per.length==36)].dropna(subset=['period'])
    levels=sub.groupby('pitch',as_index=False).period.mean()
    xp=levels.pitch.to_numpy();yp=levels.period.to_numpy();xx=np.array([13,40])
    b.plot(xx,np.repeat(yp.mean(),2),lw=1.6,color=NAVY,ls='--',label='Fixed period')
    b.plot(xx,xx*((xp@yp)/(xp@xp)),color='#98A6B1',lw=1.5,ls=':',label='Proportional to pitch')
    for axis,clr,mark in [('X',TEAL,'o'),('Y',ORANGE,'s')]:
        q=sub[sub.axis==axis]
        b.scatter(q.pitch,q.period,color=clr,marker=mark,label=axis+' flank',s=40,ec='white',lw=.6,zorder=3)
    b.set(xlim=(12.5,40),ylim=(5,26),xlabel='Nominal bar pitch (object pixels)',ylabel='2 × peak-to-trough distance (px)')
    b.legend(ncol=2,frameon=False,fontsize=8.2,loc='lower right',handlelength=1.9,columnspacing=1.1)
    c.set_title('C   Texture added in two blank areas')
    sub=patch[(patch.arm=='SN')&(patch.step=='change')&(patch.axis=='all')]
    for i,(tag,col,name) in enumerate([('white',TEAL,'White reference'),('left',BLUE,'Second patch')]):
        v=sub[sub.patch==tag].groupby('radius').power.mean()
        peak=v.loc[10:112].idxmax()
        c.plot(v.index,v,lw=1.95,color=col,label=f'{name}  ·  {peak} cycles')
    r=pd.read_csv(T/'optics.csv')
    ref=r[(r.arm=='SN')&(r.step==1000)].groupby('name').cycles_per_field.mean()
    limit=ref['Inner support limit']
    c.axvspan(limit-5,limit+5,color='#6c8495',alpha=.1,linewidth=0)
    c.axvline(limit,c=MUTED,ls='--',lw=1.1)
    c.text(limit+2,.93,'Inner limit',va='top',size=8.7,color=MUTED,transform=c.get_xaxis_transform())
    c.set(xlim=(0,110),ylim=(0,sub.groupby(['patch','radius']).power.mean().max()*1.19),
          xlabel='Cycles across the 896-pixel field',ylabel='Radial power per mode')
    c.legend(loc='upper right',fontsize=8.2,frameon=False,bbox_to_anchor=(1,.80))
    d.set_title('D   Which bands increased rim contrast?')
    q=tbl[(tbl.position=='fixed500')&(tbl.metric=='contrast')&(tbl.arm=='SN')]
    bins=[(0,25),(26,36),(37,46),(47,60),(61,82),(83,700)]
    lab=['0–25','26–36','37–46','47–60','61–82','83+']
    heights=[100*q[q.radius.between(u,v)].delta.sum()/q.delta.sum() for u,v in bins]
    d.bar(np.arange(6),heights,width=.71,color=['#97AEBB']*2+[TEAL,TEAL]+['#97AEBB']*2)
    for i,y in enumerate(heights):d.text(i,y+.98,f'{y:.1f}%',ha='center',size=9.1,weight='bold')
    d.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    d.set(xticks=np.arange(6),xticklabels=lab,ylim=(min(0,min(heights)-1),max(heights)+6),
          xlabel='Cycles across the 896-pixel field',ylabel='Share of contrast growth')
    f.text(.048,.052,'B uses 10 clear outer flanks across 6 bar pitches. C shows the spectrum of intensity at 1,000 updates minus intensity at 200, averaged across splits.',size=9.1,color=MUTED)
    f.text(.048,.026,'D sums signed Fourier contributions to the same change at three edges. Peak and trough locations are fixed at update 500. Bands have different widths.',size=9.1,color=MUTED)
    finish(f,ROOT/'frequency',True)
def spectra():
    p=pd.read_csv(T/'white_power.csv')
    cov=pd.read_csv(T/'coverage.csv')
    f=figure(12.15,7.65,'A second look at the blank patch',
        'White reference   /   Power per Fourier mode   /   Horizontal and vertical axes in cycles across the 896-pixel field   /   Same log color scale')
    with np.load(T/'maps.npz') as maps:
        for j,(key,title) in enumerate([('SN_200','Original at 200'),('SN_1000','Original at 1,000'),
                                       ('SN_change','Original · change'),('DS_change','Direct + smooth · change')]):
            a=f.add_axes([.059+j*.239,.527,.192,.305])
            a.set_title(title,size=10.5,pad=6)
            img=a.imshow(maps[key],extent=(-150.5,150.5,150.5,-150.5),norm=LogNorm(.0005,6),cmap='magma',interpolation='nearest')
            a.set(xticks=[-60,0,60],yticks=[-60,0,60],xlim=(-95,95),ylim=(95,-95))
            a.tick_params(labelsize=8)
    a=f.add_axes([.08,.139,.364,.254]);b=f.add_axes([.565,.139,.38,.254])
    for ax in [a,b]:
        style(ax);ax.set_xlim(0,110)
        ax.set_xlabel('Cycles across the image')
    a.set_title('Radial power in the change from 200 to 1,000')
    for arm in ['SN','DS']:
        q=p[(p.arm==arm)&(p.axis=='all')&(p.patch=='white')&(p.step=='change')].groupby('radius').power.mean()
        a.plot(q.index,q.values,c=PALETTE[arm],lw=2.1,label=SHORT[arm])
    a.legend(frameon=False,fontsize=9)
    a.set_ylim(bottom=0);a.set_ylabel('Power per mode')
    b.set_title('Geometric coverage at 1,000 updates')
    v=cov[(cov.arm=='SN')&(cov.step==1000)].groupby('radius')[['inner','outer']].mean()
    for key,c,label in [('inner',NAVY,'Center, rings 1–2'),('outer',BLUE,'Rings 4–6')]:
        b.plot(v.index,v[key],color=c,lw=2.15,label=label)
    b.axvline(42,ls='--',lw=1,color=MUTED)
    b.set_ylabel('Mean overlapping pupils')
    b.set_ylim(bottom=0)
    b.legend(frameon=False,fontsize=9)
    f.text(.048,.022,'Coverage counts fitted-radius circular pupils averaged over directions. It describes field support. The maps above show intensity, which mixes frequencies.',size=9.2,color=MUTED)
    finish(f,ROOT/'spectra')
if __name__=='__main__':profiles();frequency();spectra()
