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
colors={'ref':muted,'cnn':'#4F5661','pixel':'#675196','local':'#007869','point':'#1960a3','attention':'#aa4a0c'}
names={'ref':'Ground truth','cnn':'CNN','pixel':'Pixel transformer','point':'1×1 control','local':'3×3 per capture','attention':'Previous attention'}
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
        z=image(label,k)
        show(f,x,139,w,z,1.3 if july else 1.7,july,'bilinear' if july and i==0 else 'hanning')
    foot='Bars measure contrast at the finest spacing. July has no known high-resolution target. Stronger contrast can include misplaced stripes.' if july else 'Rim is excess brightness at plain edges. Error is group 9.3 intensity RMSE in units of clear white. All images use the same intensity scale from 0 to 1.7.'
    text(f,24,h+151,foot,10.6,muted)
    save(f,stem,(960 if july else 576)/w if stem in ('July','Synthetic','Spiral') else 1)
def details():
    f=make(1502,760)
    text(f,24,14,'Fine bars and halos  /  Does local context help?',18,ink,True)
    text(f,24,53,'The last two models start with identical predictions. The 3×3 encoder adds eight neighbouring samples for each exposure before pooling across lights.',11.4,muted)
    w=207
    for i,k in enumerate(allkeys):
        x=169+i*(w+12)
        text(f,x,98,names[k] if i else 'Reference',12.5,colors[k],True)
        for level,tag in enumerate(['aligned_592300','spiral_923900']):
            syn=image(tag,k)
            for q,y in enumerate((341,470)):
                show(f,x+q*106,132+level*124,101,syn[y-32:y+32,460:524],1.7,False,'nearest')
        im=image('july',k)
        sc=4 if i else 1
        for y,left,top,ww,hh in [(395,94,215,30,18),(539,33,87,52,32)]:
            show(f,x,y,w,im[sc*top:sc*(top+hh),sc*left:sc*(left+ww)],1.7,False,'nearest' if i else 'bilinear')
    for y,a,b in [(158,'Rings 01','Group 9.3'),(284,'Spiral 01','Group 9.3'),(432,'July','Group 9.3'),(578,'July','Square edge')]:
        text(f,24,y,a,12,ink,True);text(f,24,y+23,b,11,muted)
    rectbox(f,24,375,1453,1.5,light)
    text(f,24,692,'The synthetic triplets are shown together with their ground truth. The July reference is the centre exposure. Every panel uses the same scale from 0 to 1.7 times white.',10.5,muted)
    text(f,24,720,'Previous attention pools individual readings. The 1×1 control adds nonlinear features from each reading. The 3×3 model can learn patterns within each image.',10.5,muted)
    save(f,'Details',1.5)
if __name__=='__main__':
    for tag,stem in [('july','July'),('aligned_592300','Synthetic'),('spiral_923900','Spiral'),('rotate_592312','Rotated'),('nominal','Nominal')]:full(tag,stem)
    details()
