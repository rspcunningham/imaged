"""Matched intensity plots. The arrays remain in the original chart coordinates."""
from sampling import *
from settings import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from matplotlib.ticker import PercentFormatter
ink='#163147';mute='#476478';grid='#dce6ed'
mpl.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
                    'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True,'font.size':10.5,
                    'text.color':ink,'axes.labelcolor':mute,'xtick.color':mute,'ytick.color':mute})
def fig(w,h):
    return plt.figure(figsize=(w/96,h/96))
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
    dest=P/f'Attention-{key}.png'
    f.savefig(dest,dpi=96,facecolor='white')
    if large:
        f.savefig(P/f'Attention-{key}-full.png',dpi=large,facecolor='white')
    plt.close(f)
colors={'base':'#4C6277','wide':'#A84E22','slide':'#1D68AB','both':'#7655A1','pixel':'#067763','cnn':'#305347','ref':ink}
def name(k):return DESC[k]
def get(k,case):
    if k=='ref':
        if case=='syn':return (np.load(DEMO/'target.npy').astype(float)/.55)**2
        img=np.load(J/'observations.npy',mmap_mode='r')[0].astype(float)
        return img/crop(img,white).mean()
    a=np.load(D/k/f'{case}.npy').astype(float)**2
    if case=='syn':return a/.55**2
    w=crop(a,white).mean()
    assert abs(w-float((D/k/'white.txt').read_text()))<1.e-6
    return a/w
def charts(case,wide=False):
    syn=case=='syn'
    w,h=264,(264 if syn else 357.5)
    f=fig(1699,161+h)
    lab(f,20,14,('Synthetic chart' if syn else 'July chart')+'   /   Token width and local attention',ink,17,True)
    lab(f,20,52,'Each transformer uses 97 measurements in one pass. All trained on the same 2,048 scenes for 10,000 updates. Ring 3 is excluded.',mute,11.1)
    for i,k in enumerate(['ref']+MODELS):
        x=20+(w+15)*i
        if k=='ref':
            label,sub=('Ground truth','Known object intensity') if syn else ('Centre LED','Single exposure')
        else:label,sub=NAMES[k],name(k)
        lab(f,x,88,label,colors[k],14.0,True)
        lab(f,x,115,sub,mute,10.8)
        a=get(k,case)
        if not syn:a=crop(a,rect)
        show(f,x,143,w,h,np.sqrt(a.clip(min=0)) if wide else a,2.4 if wide else (1.7 if syn else 1.3),
             not syn,'bilinear' if not syn and k=='ref' else 'hanning')
    save(f,('synthetic' if syn else 'July')+('-range' if wide else ''),large=96*(576 if syn else 960)/w)

def details():
    f=fig(1568,696)
    lab(f,20,14,'Finest bars and edge brightness',ink,17,True)
    lab(f,20,52,'Fixed positions in every column. White is 1.7 times the clear background. No adjustments to edge sharpness.',mute,11)
    for i,k in enumerate(['ref']+MODELS):
        x=142+i*237
        lab(f,x,92,NAMES.get(k,'Reference'),colors[k],13.4,True)
        lab(f,x,119,name(k) if i else 'Truth or centre LED',mute,9.9)
        a=get(k,'syn')
        for j,y in enumerate([341,470]):
            show(f,x+j*112,151,108,108,a[y-32:y+32,460:524],1.7,False,'nearest')
        b=get(k,'july')
        show(f,x,299,220,132,crop(b,(546,309,576,327)),1.7,False,'bilinear' if not i else 'nearest')
        show(f,x,477,220,135.38,crop(b,(485,181,537,213)),1.7,False,'bilinear' if not i else 'nearest')
    for y,s,l in [(180,'Synthetic','Group 9.3'),(337,'July','Group 9.3'),(513,'July','Square edge')]:
        lab(f,20,y,s,ink,12.1,True);lab(f,20,y+25,l,mute,10.5)
    lab(f,20,650,'The two synthetic triplets are shown together. The July crops retain their original spacing. The reference column uses one camera exposure for July.',mute,10.7)
    save(f,'detail',192)

def shifted(case='july'):
    syn=case=='syn'
    w=190;h=95 if syn else 114
    gap=35
    height=182+(len(MODELS)+1)*(h+gap)+38
    f=fig(1314,height)
    lab(f,24,16,('Synthetic' if syn else 'July')+'   /   Shift all 97 exposures, then undo the shift in the output',ink,16.5,True)
    lab(f,24,54,'Each row uses frozen weights. Every panel shows the same physical bars. Only the pixel origin changes.',mute,11.2)
    for j,step in enumerate([0,1,2,4,8]):
        lab(f,249+j*209,97,['Original origin','Right 1 pixel','Right 2 pixels','Right 4 pixels','Right 8 pixels'][j],ink,12.1,True)
    for i,k in enumerate(MODELS+['cnn']):
        y=135+i*(h+gap)
        lab(f,24,y+h/2-22,NAMES[k],colors[k],13.3,True)
        lab(f,24,y+h/2+6,name(k) if k!='cnn' else 'Translation control',mute,9.7)
        a=np.load(D/k/f'{case}_crops.npy').astype(float)**2
        a/=.55**2 if syn else float((D/k/'white.txt').read_text())
        tab=pd.read_csv(D/k/f'{case}_shifts.csv')
        metric='change_intensity'
        for j,idx in enumerate([0,1,2,4,64]):
            x=249+j*209
            z=np.hstack(a[idx]) if syn else a[idx]
            show(f,x,y,w,h,z,1.7,False,'nearest')
            lab(f,x+w/2,y+h+4,f'{tab[metric][idx]:.1%}',colors[k],10.6,True,'center')
    lab(f,24,height-60,'Numbers show the RMS change in the finest bars from the original position, as a percentage of clear white. Zero means no change.',mute,10.9)
    lab(f,24,height-33,'Two pixels realign the 2×2 patches. Eight also realign the attention windows. The CNN is a control for the shift and alignment procedure.',mute,10.9)
    save(f,('synthetic' if syn else 'July')+'-shifts',192)

def spread(summary):
    f=fig(1284,733)
    lab(f,24,13,'Does the reconstruction depend on where the image starts?',ink,16.7,True)
    lab(f,24,51,'The same 97 images are shifted by 0–7 camera pixels on each axis. Each shift is removed before measuring the finest bars.',mute,11)
    names=MODELS+['cnn']
    for j,case in enumerate(['syn','july']):
        z=summary[summary.chart==case].set_index('model')
        ax=pane(f,186+j*625,145,399,166)
        ax.set_axisbelow(True);ax.grid(axis='x',color=grid)
        ax.set_title(('Synthetic' if not j else 'July')+'   /   Variation at the same pixels',loc='left',fontsize=12.5,pad=17,weight='bold')
        maxx=100*summary.rms_shift.max()*1.32
        for i,k in enumerate(names):
            val=100*z.at[k,'rms_shift']
            ax.barh(i,val,height=.55,color=colors[k])
            ax.text(val+.016*maxx,i,f'{val:.1f}%',color=colors[k],weight='bold',fontsize=10,va='center')
        ax.set_xlim(0,maxx)
        ax.set_yticks(range(6),[NAMES[k] for k in names]);ax.invert_yaxis()
        ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
        ax.set_xlabel('RMS variation across shifts, relative to white',labelpad=8)
        bx=pane(f,186+j*625,448,399,165)
        bx.grid(axis='x',color=grid);bx.set_axisbelow(True)
        bx.set_title('Synthetic   /   Finest bar error' if not j else 'July   /   Finest stripe strength',loc='left',fontsize=12.5,pad=16,weight='bold')
        for i,k in enumerate(names):
            tab=pd.read_csv(D/k/f'{case}_shifts.csv').iloc[:64]
            p=tab['finest_intensity_rmse' if not j else 'bf_modulation'].values
            bx.scatter(p,np.linspace(i-.22,i+.22,len(p)),c=colors[k],alpha=.47,s=11,lw=0)
            bx.plot(p.mean(),i,marker='D',ms=7,mec=colors[k],mfc='white',mew=1.8)
        bx.set_yticks(range(6),[NAMES[k] for k in names]);bx.invert_yaxis()
        bx.set_xlabel(['Intensity RMSE against ground truth','Modulation relative to white'][j],labelpad=8)
    lab(f,24,680,'Top   /   Zero means the bars are identical after every shift. The score uses both orientations of group 9.3.',mute,10.7)
    lab(f,24,705,'Bottom   /   Each dot is one grid position. Diamonds mark means. July stripe strength alone cannot establish fidelity.',mute,10.7)
    save(f,'shift-sensitivity',192)
if __name__=='__main__':
    charts('july');charts('syn');charts('july',True)
    details();shifted('july');shifted('syn');spread(pd.read_csv(D/'summary.csv'))
