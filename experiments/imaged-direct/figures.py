"""Matched intensity plots. The arrays remain in the original chart coordinates."""
from study import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from matplotlib.ticker import PercentFormatter
ink='#163147';mute='#476478';grid='#dce6ed'
titles={'truth':'Ground truth','centre':'Centre LED','original':'Original solver','cnn':'CNN','transformer':'Transformer'}
colors=dict(zip(titles,['#526C7A',ink,'#B54420','#1D61A0','#007964']))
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
    dest=P/f'One-pass-{key}.png'
    f.savefig(dest,dpi=96,facecolor='white')
    if large:
        f.savefig(P/f'One-pass-{key}-full.png',dpi=large,facecolor='white')
    plt.close(f)
def full(syn=False,wide=False,n=1000):
    data=synthetic() if syn else {k:crop(v,rect) for k,v in july(n).items()}
    desc={'truth':'Known amplitude squared','centre':'Single exposure','original':f'{n:,} updates'+(' · true phase' if syn else ''),
          'cnn':'One pass  ·  115,552 parameters','transformer':'One pass  ·  113,424 parameters'}
    h,w=(288,288) if syn else (455,336)
    width=(w+16)*len(data)+24
    f=fig(width,h+83)
    for i,(k,a) in enumerate(data.items()):
        x=20+(w+16)*i
        lab(f,x,11,titles[k],colors[k],15,True)
        lab(f,x,38,desc[k],mute,10.5)
        show(f,x,65,w,h,np.sqrt(a.clip(min=0)) if wide else a,2.4 if wide else (1.7 if syn else 1.3),
             not syn,'bilinear' if k=='centre' else 'hanning')
    key='synthetic' if syn else ('July' if n==1000 else f'July-{n}')
    save(f,key+('-range' if wide else ''),large=96*(576 if syn else 960)/w)

def detail():
    syn=synthetic()
    real=july()
    f=fig(1248,690)
    lab(f,24,13,'The finest bars and the white rim',ink,17,True)
    lab(f,24,48,'The first column shows the true synthetic pattern or the July centre exposure. All crops use the same intensity scale.',mute,11)
    for i,k in enumerate(['truth','original','cnn','transformer']):
        x=142+i*276
        lab(f,x,88,'Reference' if i==0 else titles[k],colors[k],14,True)
        a=syn[k]
        for j,cy in enumerate([341,470]):
            show(f,x+132*j,122,128,128,a[cy-32:cy+32,460:524],1.7,False,'nearest')
        raw=(i==0)
        a=real['centre' if raw else k]
        interp='bilinear' if raw else 'nearest'
        show(f,x,285,260,156,crop(a,(546,309,576,327)),1.7,False,interp)
        show(f,x,477,260,160,crop(a,(485,181,537,213)),1.7,False,interp)
    for y,s in [(162,'Synthetic'),(337,'July'),(531,'July')]:
        lab(f,24,y,s,ink,12,True)
        lab(f,24,y+24,'Group 9.3' if y!=531 else 'Square edge',mute,10.6)
    lab(f,24,657,'Black is zero. White is 1.7 times the clear background. No image has been sharpened or shifted to match another.',mute,10.8)
    save(f,'detail',192)

def plots():
    syn=synthetic()
    real=july()
    f=fig(1260,685)
    lab(f,24,14,'Stripe shape and edge overshoot',ink,17,True)
    lab(f,24,50,'Intensity relative to clear glass. The dashed lines mark the reference white. The July curves share fixed coordinates.',mute,11)
    for col in range(2):
        for row in range(2):
            ax=pane(f,84+col*612,141+row*269,510,170)
            ax.grid(axis='y',color=grid)
            ax.axhline(1,ls='--',lw=1.3,color='#89a1b2')
            ax.set_title([['Synthetic   /   Finest vertical bars','Synthetic   /   Plain square edge'],['July   /   Finest vertical bars','July   /   Small square edge']][row][col],
                       fontsize=12.2,pad=11,weight='bold')
            for k in ['centre' if row else 'truth','original','cnn','transformer']:
                if row:
                    a=real[k]
                    if k=='centre':
                        q=(np.arange(1440)-1.5)/4
                        a=map_coordinates(a,np.meshgrid(q,q,indexing='ij'),order=1,mode='nearest')
                    if col:
                        t=np.arange(-20,36)
                        p=a[t+225+688,500:560].mean(1)
                    else:
                        b=next(v for v in LAYOUTS['bf'].itertuples() if v.name=='9.3 X')
                        t=np.arange(-24,25)
                        p=map_coordinates(a,[b.y+688+np.arange(-9,10)[:,None]+0*t,b.x+16+t+0*np.arange(-9,10)[:,None]],order=1).mean(0)
                else:
                    a=syn[k]
                    if col:
                        t=np.arange(-20,36)
                        p=a[110+t,50:95].mean(1)
                    else:
                        t=np.arange(-24,25)
                        p=a[333:350,492+t].mean(0)
                ax.plot(t,p,label=titles[k],lw=2,color=colors[k])
            ax.set_ylabel('Relative intensity')
            ax.set_ylim(bottom=-.035)
            if col:ax.axvline(-.5,ls=':',color=mute)
            ax.set_xlabel('Object pixels from '+('edge' if col else 'middle bar'))
    items={l.get_label():l for ax in f.axes for l in ax.lines if not l.get_label().startswith('_')}
    f.legend(list(items.values()),list(items),frameon=False,ncol=5,loc='upper right',bbox_to_anchor=(.99, .99),fontsize=10.6)
    lab(f,24,644,'Each curve averages a strip across one feature. The numerical scores combine both bar orientations and multiple edges.',mute,10.7)
    save(f,'profiles',192)
if __name__=='__main__':
    full();full(True);full(wide=True);full(n=200);detail();plots()
