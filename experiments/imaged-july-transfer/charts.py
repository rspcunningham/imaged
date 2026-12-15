"""Figures for the July field analysis."""
from exchange import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter
ink='#172f46'; dim='#485f72'; teal='#00796e'; rust='#c04422'; blue='#265587'; faint='#dbe4ec'; highlight='#fee8cb'; orange='#ad4213'
col={200:blue,500:teal,1000:rust}
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':dim,'xtick.color':dim,
    'ytick.color':dim,'font.size':10,'axes.titlesize':12,'axes.titleweight':'bold','axes.titlecolor':ink,
    'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,'axes.spines.bottom':False,
    'xtick.major.size':0,'ytick.major.size':0,'xtick.major.pad':6,'ytick.major.pad':5,'axes.labelpad':7,
    'axes.axisbelow':True,'lines.solid_capstyle':'round','svg.fonttype':'none'})
def caption(fig,main,small):
    fig.text(.052,.958,main,fontsize=18,weight='bold',va='top')
    fig.text(.052,.902,small,color=dim,fontsize=10.6,va='top')
def style(ax,title):
    ax.set_title(title,loc='left',pad=13)
    ax.grid(axis='y',color=faint,lw=.8)
def guide(ax,end=88):
    ax.axvspan(44,48,color=highlight,alpha=.87,zorder=-3,lw=0)
    for cut in (BF,OUT):
        if cut<end:ax.axvline(cut,c=dim,lw=1,ls=(0,(3,3)),alpha=.95,zorder=-1)
    ax.set(xlim=(8,end),xticks=np.arange(10,end,10))
def save(fig,title):
    fig.savefig(R/(title+'.png'),dpi=175,facecolor='white')
    fig.savefig(R/(title+'.svg'),facecolor='white')
    plt.close(fig)
def overview():
    b=pd.read_csv(T/'field_summary.csv')
    s=pd.read_csv(T/'swap_summary.csv',dtype={'band':str})
    f,axs=plt.subplots(2,2,figsize=(12,8.7))
    f.subplots_adjust(left=.073,bottom=.122,right=.971,top=.755,wspace=.205,hspace=.45)
    caption(f,'The July halo grows most strongly just beyond bright-field coverage',
            'USAF target   /   Complex field measured against a registered chart   /   Four splits of one capture set   /   Ring 3 excluded')
    handles=[Line2D([],[],color=col[n],lw=2.5,label=f'{n:,} updates') for n in steps]+[
        Line2D([],[],color=dim,lw=1,ls='--',label='Coverage limits at 42.4 and 81.4'),Patch(color=highlight,label='44–48 cycles')]
    f.legend(handles=handles,loc='upper left',bbox_to_anchor=(.045,.866),ncol=5,frameon=False,handlelength=2,columnspacing=2.1)
    for ax,(metric,title,lim,ticks) in zip(axs.flat,[
        ('rms','A   Total magnitude relative to the chart',(0,3.08),[0,1,2,3]),
        ('mod','B   Magnitude of the fitted chart response  |H|',(0,1.08),[0,.25,.5,.75,1]),
        ('angle_mae','C   Mean absolute Fourier phase difference',(0,102),[0,30,60,90])]):
        style(ax,title);guide(ax)
        for n in steps:
            d=b[(b.step==n)&(b.low>=8)]
            ax.plot(d.low+2,d[metric],color=col[n],lw=2.35,marker='o',ms=3.7,mew=0)
        ax.set(ylim=lim,yticks=ticks)
        if metric=='angle_mae':
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{int(x)}°'))
        else:
            ax.axhline(1,color=dim,lw=1,ls=':',alpha=.9)
    ax=axs[1,1]
    style(ax,'D   Reduction in overshoot after a band swap')
    d=s[s.band.str.fullmatch('[0-9]{2}')&(s.operation=='both')].copy()
    d['x']=d.band.astype(int)+2
    d['y']=100*(s.loc[s.band=='1000','peak'].item()-d.peak)
    guide(ax)
    ax.axhline(0,c=dim,lw=.9)
    ax.bar(d.x,d.y,width=3.35,color=[rust if i==46 else blue for i in d.x],zorder=3)
    ax.set(ylim=(-5.8,26.8),yticks=[-5,0,5,10,15,20,25])
    ax.annotate('22.0 percentage points',xy=(46,22.03),xytext=(50,22.6),fontsize=9.6,weight='bold',color=rust)
    for ax in axs[1]:ax.set_xlabel('Spatial frequency  (cycles per 896-pixel field)')
    f.text(.052,.028,'Each bar replaces one four-cycle band of the 1,000-update field with its 200-update values. Positive bars mean a weaker halo.',size=10,color=dim)
    save(f,'transfer')
def states(k):
    u,v=obj(k,200),obj(k,1000)
    U,V=fft2(u),fft2(v)
    m=(rho>=44)&(rho<48)
    w=(rho>=40)&(rho<60)
    scale=np.linalg.norm(U[w])/np.linalg.norm(V[w])
    return {'200':u,'1000':v,'44–48 restored':normalized(v+ifft2(m*(U-V))),
            '40–60 scaled':normalized(v+ifft2(w*V*(scale-1)))}
def image_data():
    shots={};profiles=[];bars=[]
    chart=pd.read_csv(T/'bf.csv')
    for k in range(4):
        for label,z in states(k).items():
            im=abs(z)**2
            shots[label]=shots.get(label,0)+im/4
            for e,(a,b,y) in zip(subjects,edges):
                for p in range(-10,36):
                    profiles.append(dict(fold=k,feature=e,label=label,offset=p,intensity=im[y+p,a:b].mean()))
            for line in chart.itertuples():
                if line.axis=='S':continue
                p=line.pitch
                cx,cy=(line.x,line.y) if line.axis=='X' else (line.y,line.x)
                img=im if line.axis=='X' else im.T
                # Measure exactly two periods centred on the middle stripe.
                x=np.arange(int(np.ceil(cx-p)),int(np.ceil(cx+p)))
                y=np.arange(int(np.ceil(cy-.6*p)),int(np.ceil(cy+.6*p)))
                g=img[np.ix_(y,x)].mean(axis=0)
                angle=(x-cx)*2*np.pi/p
                A=np.column_stack([np.ones_like(angle),-np.cos(angle),-np.sin(angle)])
                b,c,s=np.linalg.lstsq(A,g,rcond=None)[0]
                bars.append(dict(fold=k,label=label,feature=line.name,frequency=N/p,dc=b,cosine=c,sine=s,amplitude=np.hypot(c,s)))
    signals=pd.DataFrame(bars);signals.to_csv(T/'bars.csv',index=False)
    print(signals.groupby(['feature','label']).amplitude.mean().unstack().round(3).to_string())
    curves=pd.DataFrame(profiles);curves.to_csv(T/'display_profiles.csv',index=False)
    return shots,curves
def example():
    shots,curves=image_data()
    led=pd.read_csv(T/'led_summary.csv')
    f=plt.figure(figsize=(12.3,9.0))
    caption(f,'Changing band strength alone reduces the bright rim',
        'July intensity on one shared scale   /   Each crop averages four reconstructions   /   Overshoot is measured on each fit before averaging')
    titles=['200 updates','1,000 updates','Restore 44–48','Scale 40–60 by ≈0.52']
    colors=[blue,rust,'#8653a3',teal]
    for j,((label,im),title,color) in enumerate(zip(shots.items(),titles,colors)):
        ax=f.add_axes([.049+.232*j,.546,.221,.266])
        ax.imshow(im[451:643,455:699],vmin=0,vmax=1.8,cmap='gray',interpolation='nearest',aspect='equal')
        ax.axis('off')
        ax.set_title(title,color=color,pad=10,fontsize=11.6)
        t=curves.query('0<=offset and offset<14 and label==@label').groupby(['fold','feature']).intensity.max().mean()
        ax.text(.5,-.075,f'{(t-1)*100:.1f}% mean overshoot',transform=ax.transAxes,ha='center',va='top',color=color,weight='bold',size=10.8)
    ax=f.add_axes([.07,.147,.413,.272])
    style(ax,'Intensity across the three outer edges')
    for (label,im),color in zip(shots.items(),colors):
        g=curves[curves.label==label].groupby('offset').intensity.mean()
        ax.plot(g.index,g,color=color,lw=2.3)
    ax.axhline(1,lw=1,ls='--',color=dim)
    ax.axvline(0,lw=1,ls=':',color=dim)
    ax.set(xlim=(-9,35),ylim=(0,1.82),yticks=[0,.5,1,1.5],xlabel='Object pixels from the original edge marker')
    ax.text(-8.85,1.04,'White',size=9,color=dim)
    ax=f.add_axes([.557,.147,.41,.272])
    style(ax,'Change in mean held-out loss by LED ring')
    for n,(source,c) in enumerate(zip(['44-48_both','40-60_scale'],colors[2:])):
        d=led[led.condition==source].sort_values('ring')
        x=np.arange(len(d))+(n-.5)*.36
        ax.bar(x,d.change,width=.32,color=c)
        for j,(p,t) in enumerate(zip(x,d.change)):
            if (n==0 and j<2):continue
            ax.text(p+(-.05 if n==0 else .07),t+.24 if t>0 else t-.36,f'{t:+.1f}',color=c,fontsize=9.0,weight='bold',ha='center',va='bottom' if t>0 else 'top')
    ax.set(xticks=np.arange(5),xticklabels=['1','2','4','5','6'],yticks=[0,3,6,9],ylim=(-2.05,11))
    ax.axhline(0,color=dim,lw=.8)
    ax.axvline(1.5,ls='--',lw=1,c=dim)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:.0f}%'))
    ax.text(.20,-.20,'Bright-field',transform=ax.transAxes,ha='center',color=dim)
    ax.text(.687,-.20,'Dark-field',transform=ax.transAxes,ha='center',color=dim)

    f.text(.05,.036,'Both edits start from the 1,000-update field. Scaling preserves phase. Held-out loss uses a fresh gain and background per LED.',color=dim,size=10)
    save(f,'interventions')
def geometry():
    f=plt.figure(figsize=(11.8,7.4))
    caption(f,'The drop in agreement survives changes in chart registration',
        'Cyan outlines show the bright-field registration. White dashed lines mark the spatial mask at half height.')
    ax=f.add_axes([.046,.115,.436,.69])
    img=np.mean([abs(obj(k,500))**2 for k in range(4)],axis=0)
    ax.imshow(img,cmap='gray',vmin=0,vmax=1.55)
    ax.contour(-getref(),[.5],colors=['#21f2ee'],linewidths=.8)
    ax.contour(M['full'],[.5],colors=['white'],linestyles='dashed',linewidths=1.0)
    ax.set(xlim=(172,738),ylim=(643,82));ax.axis('off')
    ax.set_title('Reference over the 500-update intensity',pad=10,loc='left',fontsize=11.6)
    b=pd.read_csv(T/'bands.csv').query('signal=="field" and step==1000 and axis=="all"')
    opt=[('full','Primary',rust),('no86','Omit 8.6',blue),('no86or9','Omit 8.6 and 9',teal),('recon','Realign at 500','#82519d')]
    for j,(metric,title) in enumerate([('coherence','Complex correlation with the chart'),('mod','Magnitude of the fitted chart response  |H|')]):
        ax=f.add_axes([.556,.554-.405*j,.41,.242])
        guide(ax,65);style(ax,title)
        for key,label,c in opt:
            g=b[b.method==key].groupby('low')[metric].mean()
            ax.plot(g.index+2,g,color=c,label=label,lw=2.1,marker='o',ms=3)
        ax.set(ylim=(0,1.02),yticks=[0,.25,.5,.75,1])
        if j==0:ax.legend(ncol=2,fontsize=9.2,frameon=False,loc='lower left',columnspacing=1.1)
        else:ax.set_xlabel('Spatial frequency  (cycles per 896-pixel field)')
    f.text(.052,.041,'The vertical line marks 42.4 cycles per field. The shaded band covers 44–48. All curves use the same 1,000-update fields.',color=dim,fontsize=10)
    save(f,'registration')
if __name__=='__main__':
    overview()
    example()
    geometry()
