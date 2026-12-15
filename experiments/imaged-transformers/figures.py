"""Side-by-side display of measured reconstructions. No translation or sharpening."""
from scores import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from matplotlib.ticker import PercentFormatter,MaxNLocator
from plot import dx
ink='#163147';mute='#476478';grid='#dce6ed'
color=[ink,'#1D61A0','#007B67','#804A9F']
labels=['Frozen CNN','Iterative transformer','Cold diffusion']
mpl.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
                    'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True,'font.size':10.5,
                    'text.color':ink,'axes.labelcolor':mute,'xtick.color':mute,'ytick.color':mute})
def lab(f,x,y,s,clr=ink,sz=12,bold=False,ha='left'):
    w,h=f.get_size_inches()*96
    f.text(x/w,1-y/h,s,color=clr,fontsize=sz,weight='bold' if bold else 'normal',ha=ha,va='top')
def pane(f,x,y,w,h):
    fw,fh=f.get_size_inches()*96
    return f.add_axes([x/fw,1-(y+h)/fh,w/fw,h/fh])
def show(f,x,y,w,h,a,lim,scale=False,interp='hanning'):
    ax=pane(f,x,y,w,h)
    ax.imshow(a,cmap='gray',vmin=0,vmax=lim,interpolation=interp,interpolation_stage='data',
              extent=(0,a.shape[1],a.shape[0],0),aspect='equal')
    if scale:
        r=a.shape[1]/240
        centre,length=22,10/dx
        bar=Line2D([(centre-length/2)*r,(centre+length/2)*r],[319*r,319*r],color='#111111',linewidth=3,solid_capstyle='butt')
        bar.set_path_effects([pe.Stroke(linewidth=5,foreground='white',capstyle='projecting'),pe.Normal()])
        ax.add_line(bar)
        text=ax.text(centre*r,314.9*r,'10 µm',fontsize=10,color='#101010',va='bottom',ha='center',weight='medium')
        text.set_path_effects([pe.withStroke(linewidth=2.7,foreground='white')])
    ax.set_axis_off()
    ax.set_xlim(0,a.shape[1]);ax.set_ylim(a.shape[0],0)
def save(f,key,large=0):
    dest=P/f'FPM-{key}.png'
    f.savefig(dest,dpi=96,facecolor='white')
    if large:
        f.savefig(P/f'FPM-{key}-full.png',dpi=large,facecolor='white')
    plt.close(f)
def arr(case):
    if case=='synthetic':
        truth=np.load(DEMO/'target.npy').astype(float)
        return [(z/.55)**2 for z in [truth]+[read('syn',k) for k in methods]]
    centre=np.load(J/'observations.npy',mmap_mode='r')[0].astype(float)
    first=crop(centre,rect)/crop(centre,white).mean()
    return [first]+[crop(july_intensity(read('july',k)),rect) for k in methods]
def full(case,wide=False):
    syn=case=='synthetic'
    a=arr(case)
    titles=(['Ground truth'] if syn else ['Centre LED'])+labels
    desc=(['Synthetic chart'] if syn else ['Single exposure'])+['One pass','CNN + 8 learned updates','CNN + 8 reverse steps']
    h=336 if syn else 455
    f=plt.figure(figsize=(1432/96,(81+h)/96))
    for i,tit in enumerate(titles):
        x=20+352*i
        lab(f,x,12,tit,color[i],15,True)
        lab(f,x,39,desc[i],mute,10.5)
        show(f,x,65,336,h,np.sqrt(a[i].clip(min=0)) if wide else a[i],2.4 if wide else (1.7 if syn else 1.3),not syn,
             'bilinear' if i==0 and not syn else 'hanning')
    save(f,case+('-range' if wide else ''),large=96*(576 if syn else 960)/336)
def finest():
    f=plt.figure(figsize=(1260/96,636/96))
    lab(f,26,14,'Finest bars   /   Group 9.3',ink,17,True)
    lab(f,26,51,'Fixed positions across methods. The synthetic reference is the true object. The July reference is a single exposure.',mute,11.2)
    for i,t in enumerate(['Reference']+labels):
        x=138+i*277
        lab(f,x,94,t,color[i],13.3,True)
        a=arr('synthetic')[i]
        b=np.concatenate([a[y-34:y+34,455:529] for y in (341,470)],1)
        for z,u in enumerate([b[:,:74],b[:,74:]]):
            show(f,x+z*132,129,128,118,u,1.7,False,'nearest')
        a=arr('july')[i]
        r=a.shape[1]//240
        # Small-field [251:309,588:698] shifted into the large camera grid.
        box=a[(309-94)*r:(327-94)*r,(546-452)*r:(576-452)*r]
        show(f,x,284,260,156,box,1.7,False,'bilinear' if i==0 else 'nearest')
        # A single genuine square edge and adjacent ground.
        edge=a[(175-94)*r:(207-94)*r,(489-452)*r:(541-452)*r]
        show(f,x,470,260,160,edge,1.7,False,'bilinear' if i==0 else 'nearest')
    for y,s in [(174,'Synthetic'),(352,'July'),(528,'July')]:
        lab(f,26,y,s,ink,12,True)
        lab(f,26,y+23,'Finest bars' if y!=528 else 'Large edge',mute,10)
    save(f,'detail',192)
def deletion():
    f=plt.figure(figsize=(1210/96,500/96))
    lab(f,25,15,'Synthetic test   /   What happens when the middle bar disappears?',ink,16,True)
    lab(f,25,50,'The measurements were simulated again after deleting one bar. Values are the intensity at its centre relative to clear glass.',mute,10.8)
    tab=pd.read_csv(D/'synthetic.csv').set_index('method')
    for i,t in enumerate(['Ground truth']+labels):
        x=135+i*267
        lab(f,x,94,t,color[i],12.8,True)
        for j,s in enumerate(['Present','Removed']):lab(f,x+128*j,123,s,mute,10.4)
        for axis,y,cy in [('X',153,341),('Y',335,470)]:
            if not i:
                a=np.load(DEMO/'target.npy');b=a.copy()
                yy,xx=np.indices(a.shape)
                u,v=xx-492,yy-cy
                if axis=='Y':u,v=v,u
                b[(abs(u)<14.948/4)&(abs(v)<14.948*1.25)]=.55
                vals=[0,1]
            else:
                k=methods[i-1];a=read('syn',k);b=np.load(D/f'del_{axis}_{k}.npy')
                vals=[tab.at[k,'before_'+axis],tab.at[k,'after_'+axis]]
            for j,img in enumerate([a,b]):
                show(f,x+128*j,y,116,116,(img[cy-28:cy+28,464:520]/.55)**2,1.7,False,'nearest')
                lab(f,x+128*j+58,y+124,f'{vals[j]:.1%}',color[i],11.4,True,'center')
    for y,d in [(200,'Vertical'),(381,'Horizontal')]:lab(f,24,y,d,ink,11.8,True)
    save(f,'deleted')
def curves():
    f=plt.figure(figsize=(1230/96,676/96))
    lab(f,26,15,'What changes over eight passes?',ink,17,True)
    lab(f,26,52,'Step zero is the frozen CNN. The two models use identical inputs. All curves show evaluation results with fixed weights.',mute,11)
    tasks=[('synth_steps','halo_percent','Synthetic   /   False rim above white','Peak above white',True),
           ('synth_steps','finest_intensity_rmse','Synthetic   /   Error in the finest bars','Intensity RMSE',False),
           ('july','halo_percent','July   /   Rim above white','Peak above white',True),
           ('july','bf_modulation','July   /   Finest bar modulation','Amplitude / white',False)]
    for j,(table_name,metric,title,ylabel,pct) in enumerate(tasks):
        tab=pd.read_csv(D/f'{table_name}.csv')
        ax=pane(f,87+(j%2)*607,139+(j//2)*258,489,161)
        ax.grid(axis='y',color=grid)
        ax.set_xticks(range(9))
        ax.set_title(title,weight='bold',pad=11,fontsize=12)
        ax.set_ylabel(ylabel)
        if pct:ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=1))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.axhline(tab[metric].iloc[0],ls='--',lw=1.7,color=color[1],label=labels[0])
        for k in [1,2]:
            v=tab[tab.method.isin(['cnn',methods[k]])]
            ax.plot(v.step,v[metric],lw=2,marker='o',ms=5,color=color[k+1],label=labels[k])
        if j>=2:ax.set_xlabel('Refinement step')
    f.legend(*ax.get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.977,.988),frameon=False,ncol=3,fontsize=10.3)
    lab(f,26,634,'July modulation measures stripe strength at the expected spacing. Higher modulation alone cannot establish more accurate detail.',mute,10.6)
    save(f,'steps')
if __name__=='__main__':
    full('synthetic');full('july');full('july',True);finest();deletion();curves()
