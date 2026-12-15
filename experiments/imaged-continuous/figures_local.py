"""Matched coordinate visual comparisons and aggregate diagnostics."""
from analyze import *
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe
DOUT=D/(sys.argv[1] if len(sys.argv)>1 else 'out')
DATA=pd.read_csv(DOUT/'charts.csv')
JULY=pd.read_csv(DOUT/'july.csv').set_index('model')
ink='#102e43';muted='#446279';light='#d9e4ec';sea='#006c62';rust='#9e440d';blue='#254990'
colors={'ref':muted,'cnn':'#4F5661','pixel':'#675196','linear':'#007869','nonlinear':'#1960a3','attention':'#aa4a0c'}
names={'ref':'Ground truth','cnn':'CNN','pixel':'Pixel transformer','linear':'Linear','nonlinear':'Nonlinear','attention':'Attention pooling'}
allkeys=['ref']+MODELS
mpl.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0,'text.color':ink,'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted,'axes.axisbelow':True})
def make(w,h):return plt.figure(figsize=(w/96,h/96),dpi=96,facecolor='white')
def xy(f):
    return f.get_size_inches()*96
def text(f,x,y,s,size=12,color=ink,bold=False,ha='left'):
    w,h=xy(f);f.text(x/w,1-y/h,s,fontsize=size,color=color,weight='bold' if bold else 'normal',ha=ha,va='top')
def pane(f,x,y,w,h):
    fw,fh=xy(f);return f.add_axes([x/fw,1-(y+h)/fh,w/fw,h/fh])
def rectbox(f,x,y,w,h,c):
    fw,fh=xy(f);f.add_artist(Rectangle((x/fw,1-(y+h)/fh),w/fw,h/fh,facecolor=c,edgecolor='none'))
def show(f,x,y,w,z,lim,bar=False,interp='hanning'):
    a=pane(f,x,y,w,w*z.shape[0]/z.shape[1])
    a.imshow(z,cmap='gray',vmin=0,vmax=lim,interpolation=interp,interpolation_stage='data',aspect='equal',extent=[0,z.shape[1],z.shape[0],0])
    if bar:
        r=z.shape[1]/240
        mid,d=22,5*2.7/1.12
        l=a.plot([(mid-d)*r,(mid+d)*r],[319*r,319*r],color='#101820',linewidth=2.4,solid_capstyle='butt')[0]
        l.set_path_effects([pe.withStroke(linewidth=4.4,foreground='white')])
        a.text(mid*r,314*r,'10 µm',fontsize=9.5,ha='center',va='bottom',color='#101820',path_effects=[pe.withStroke(linewidth=2,foreground='white')])
    a.set_xlim(0,z.shape[1]);a.set_ylim(z.shape[0],0);a.set_axis_off()
def save(f,stem,ratio=1):
    f.savefig(DOUT/(stem+'.png'),dpi=96)
    if ratio>1 and DOUT.name=='out':f.savefig(DOUT/(stem+'-full.png'),dpi=96*ratio)
    plt.close(f)
def full(label,stem):
    july=label=='july'
    title={'spiral_923900':'New LED layout  /  97 points on a spiral','july':'July  /  Frozen transfer to the real chart','aligned_592300':'Unseen microscope 01  /  Synthetic chart','rotate_592312':'Unseen microscope 13  /  Rotated illumination array','nominal':'Original microscope  /  Synthetic chart'}[label]
    sub='97 captures   •   No fine-tuning   •   Ring 3 excluded   •   All panels use the same white region and display limits' if july else '97 captures   •   One matched set of measurements   •   Full 4× reconstructions   •   Lower fine-bar error is better'
    w=246;h=w*325/240 if july else w
    f=make(1584,183+h)
    text(f,24,14,title,17.8,ink,True)
    text(f,24,50,sub,11.5,muted)
    if not july:
        rows=DATA[DATA.seed==int(label.split('_')[-1] if '_' in label else 0)].set_index('model')
    for i,k in enumerate(allkeys):
        x=24+i*(w+12);c=colors[k]
        rectbox(f,x,91,5,17,c)
        text(f,x+11,88,'Centre LED' if july and not i else names[k],13.4,c,True)
        if not i:desc='Single exposure' if july else 'Original object'
        elif july:desc=f"Rim {JULY.loc[k,'rim']:.1f}%    /    Bars {JULY.loc[k,'bf_strength']:.3f}"
        else:desc=f"Rim {rows.loc[k,'halo_percent']:.1f}%    /    Error {rows.loc[k,'finest_intensity_rmse']:.3f}"
        text(f,x,114,desc,10.6,muted)
        z=image(DOUT,label,k)
        if july:z=crop(z,rect)
        show(f,x,139,w,z,1.3 if july else 1.7,july,'bilinear' if july and i==0 else 'hanning')
    foot='Bars measure contrast at the finest spacing. July has no known high-resolution target. Stronger contrast can include misplaced stripes.' if july else 'Rim is excess brightness at plain edges. Error is group 9.3 intensity RMSE in units of clear white. All images use the same intensity scale from 0 to 1.7.'
    text(f,24,h+151,foot,10.6,muted)
    save(f,stem,(960 if july else 576)/w if stem in ('July','Synthetic') else 1)
def details():
    f=make(1492,767)
    text(f,24,14,'What survives at the finest spacing?',18,ink,True)
    text(f,24,52,'Same coordinates across models. The first synthetic setup and July are shown at identical intensity limits, from black to 1.7 times white.',11.6,muted)
    w=209
    for i,k in enumerate(allkeys):
        x=152+i*(w+12)
        text(f,x,98,names[k] if i else 'Reference',13,colors[k],True)
        syn=image(DOUT,'aligned_592300',k)
        for q,y in enumerate((341,470)):
            show(f,x+q*107,132,102,syn[y-32:y+32,460:524],1.7,False,'nearest')
        show(f,x,250,w,syn[35:106,14:130],1.7,False,'nearest')
        im=image(DOUT,'july',k)
        for y,box in [(408,(546,309,576,327)),(554,(485,181,537,213))]:
            show(f,x,y,w,crop(im,box),1.7,False,'nearest' if i else 'bilinear')
    for y,a,b in [(160,'Synthetic','9.3 bars'),(291,'Synthetic','Plain edge'),(449,'July','9.3 bars'),(594,'July','Square edge')]:
        text(f,24,y,a,12,ink,True);text(f,24,y+23,b,11,muted)
    rectbox(f,24,392,1443,1.5,light)
    text(f,24,711,'Synthetic reference is the original object. July reference is one centre exposure. The synthetic triplets were brought together for viewing.',10.8,muted)
    save(f,'Details',2)
def aggregate():
    f=make(1440,665)
    text(f,25,14,'Synthetic transfer  /  24 unseen microscopes',18,ink,True)
    text(f,25,53,'Each dot represents one microscope imaging the same chart. Numbers show the mean. All five models saw the same 97 views per setup.',11.4,muted)
    df=DATA[DATA.case.isin(['aligned','rotate'])]
    for j,(col,heading,subtitle) in enumerate([('finest_intensity_rmse','Finest bars','Intensity error   /   lower is better'),('halo_percent','Plain edges','Rim height   /   target 0%'),('planted_rim_percent','Real bright edges','Rim height   /   target 18%')]):
        x=218+410*j
        text(f,x,108,heading,13.5,ink,True)
        text(f,x,139,subtitle,11.2,muted)
        a=pane(f,x,176,328,355)
        if j:
            low=min(-1.5,df[col].min()-.5)
            high=max(20,df[col].max()+1)
            a.set_xlim(low,high)
            a.axvline(0 if j==1 else 18,color=ink,ls='--',lw=1.4)
            a.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(100,decimals=0))
        else:a.set_xlim(max(0,df[col].min()-.04),df[col].max()+.04)
        a.set_ylim(4.5,-.5);a.set_yticks([])
        a.xaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
        a.grid(axis='x',c=light)
        for i,k in enumerate(MODELS):
            data=df[df.model==k][col].values
            center=data.mean()
            yy=i+np.random.default_rng(111).uniform(-.21,.21,len(data))
            a.axhline(i+.5,c=light,lw=.7)
            a.scatter(data,yy,s=24,alpha=.50,c=colors[k],zorder=3,linewidths=0)
            a.scatter(center,i,marker='D',edgecolor='white',lw=1,s=92,c=colors[k],zorder=4)
            if not j:text(f,25,201+71*i,names[k],12,colors[k],True)
            text(f,x+337,201+71*i,f'{center:.1f}%' if j else f'{center:.3f}',11.3,colors[k],True)
    text(f,25,588,'The first 12 setups retain the nominal array orientation. The other 12 rotate the array, with captures reordered to the nearest cyclic alignment for the baselines.',10.8,muted)
    text(f,25,619,'The dashed lines mark the known edge targets. Error is group 9.3 RMSE in units of clear white. Additional spiral layouts are scored separately.',10.8,muted)
    save(f,'Transfer',1.5)
if __name__=='__main__':
    full('july','July')
    full('aligned_592300','Synthetic')
    full('nominal','Nominal')
    details()
    if DOUT.name=='out':
        full('rotate_592312','Rotated')
        full('spiral_923900','Spiral')
        aggregate()
