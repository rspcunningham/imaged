"""Graphics for the paired ring-2 intervention. Uses only the study files."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
from scipy.fft import fft2,ifft2
from target import build
HERE=Path(__file__).resolve().parent
T=HERE/'tables'
NAVY='#142F43'; BLUE='#126392'; ORANGE='#BF4B23'; TEAL='#007665';GRAY='#5B7080';LINE='#DAE4EA'
GOLD='#EAB05B';PURPLE='#675896'
cols={'known':BLUE,'free':ORANGE}
arms={'known':'Known gains','free':'Learned gains'}
tags=[f'pos{i:+04d}' for i in [-100,-50,0,50,100]]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.4,'text.color':NAVY,'axes.labelcolor':GRAY,
 'xtick.color':GRAY,'ytick.color':GRAY,'axes.edgecolor':'#ADBFCC','axes.spines.top':False,
 'axes.spines.right':False,'axes.spines.left':False,'axes.titlelocation':'left','axes.titleweight':'bold',
 'axes.titlepad':10,'axes.titlesize':12.5,'axes.titlecolor':NAVY,'xtick.major.size':3,'ytick.major.size':0,
 'axes.axisbelow':True,'lines.solid_capstyle':'round','svg.fonttype':'none','legend.frameon':False})
def canvas(title,desc,height,wide=12):
    f=plt.figure(figsize=(wide,height),facecolor='white')
    f.text(.045,1-.39/height,title,weight='bold',size=18)
    f.text(.045,1-.70/height,desc,color=GRAY,size=10.6)
    return f
def save(f,name):
    f.savefig(HERE/f'{name}.png',dpi=160)
    f.savefig(HERE/f'{name}.svg')
    plt.close(f)
def table(name):return pd.read_csv(T/(name+'.csv'))
def values(t,arm,field,step):
    return t[(t.gain==arm)&(t.step.astype(str)==str(step))].set_index('tag').loc[tags,field].to_numpy()
def legends(f,y,lines):
    h=[Line2D([],[],color=c,lw=2.3,ls=s,marker=m,ms=6,label=t) for c,s,m,t in lines]
    f.legend(handles=h,loc='center',bbox_to_anchor=(.5,y),ncol=len(lines),columnspacing=2.2,handlelength=2.4)
def plotpair(ax,x,t,field,step):
    for arm,m in zip(arms,['o','s']):
        ax.plot(x,values(t,arm,field,step),color=cols[arm],lw=2.1,marker=m,ms=7 if m=='o' else 5.5,
                markeredgewidth=1.,markeredgecolor=cols[arm],mfc='white' if m=='o' else cols[arm],zorder=5)
def header():return [(BLUE,'-','o',arms['known']),(ORANGE,'-','s',arms['free'])]
def overview():
    geo=table('geometry').set_index('tag').loc[tags]
    x=geo.boundary.to_numpy()
    t=table('summary');p=table('peaks')
    f=canvas('What moved when we changed ring 2?',
      'Noiseless chart   /   Same dark-field views, pupil, backgrounds and starting object   /   All frequencies in cycles across the July field',8.7)
    legends(f,.862,header()+[(TEAL,'--',None,'Bright-field limit'),(PURPLE,':',None,'Dark-field coverage peak')])
    for col,n in enumerate([200,1000]):
        for row in [0,1]:
            ax=f.add_axes([.082+.478*col,.532-.383*row,.393,.241])
            ax.set_xlim(34.8,52.1)
            ax.set_xticks(x,[f'{v:.1f}' for v in x])
            ax.grid(axis='y',color=LINE)
            if row==0:
                ax.set_title(f'Peak in clear areas   ·   {n:,} updates')
                ax.set_ylabel('Cycles per field')
                ax.set_ylim(28,92)
                ax.set_yticks([30,40,50,60,70,80,90])
                ax.plot(x,x,'--',lw=1.65,color=TEAL)
                ax.axhline(geo.outer_peak.iloc[0],color=PURPLE,ls=':',lw=2.)
                plotpair(ax,x,p,'blank10_peak',n)
            else:
                ax.set_title(f'Overshoot on plain edges   ·   {n:,} updates')
                ax.set_ylabel('Peak above white')
                ax.set_ylim(.25,.60);ax.set_yticks([.3,.4,.5,.6])
                ax.yaxis.set_major_formatter(PercentFormatter(1,0))
                plotpair(ax,x,t,'peak_plain',n)
                ax.set_xlabel('Bright-field limit set by ring 2')
    f.text(.045,.047,'The peak is the strongest radial power per mode in clear areas, searched over 10–112 cycles. The edge metric averages 12 individual peaks.',color=GRAY,size=9.8)
    save(f,'overview')
def spectra():
    x=table('geometry').set_index('tag').loc[tags].boundary
    f=canvas('More than one scale appears in the clear areas',
      'Radial power of intensity error on known white regions   /   Each row is normalized to its own maximum between 10 and 112 cycles',7.1)
    d=table('spectra')
    for r,arm in enumerate(arms):
        for c,step in enumerate(['200','1000','delta']):
            ax=f.add_axes([.092+.302*c,.537-.352*r,.267,.237])
            a=d[(d.gain==arm)&(d.step.astype(str)==step)].pivot(index='tag',columns='q',values='blank10_s').loc[tags,10:112].to_numpy()
            a/=a.max(axis=1,keepdims=True)
            im=ax.imshow(a,origin='lower',extent=(9.5,112.5,-.5,len(tags)-.5),aspect='auto',cmap='magma',vmin=0,vmax=1,interpolation='nearest')
            ax.set_yticks(range(len(tags)),[f'{q:.1f}' for q in x] if c==0 else [])
            ax.set_xticks([20,40,60,80,100])
            ax.plot(x,np.arange(len(tags)),'o',mfc='none',mec='white',mew=1.35,ms=7)
            ax.axvline(40.53,color='#79ECFA',ls=':',lw=1.8)
            ax.set_title(arms[arm]+'   /   '+{'200':'200','1000':'1,000','delta':'Late change'}[step],size=11.4)
            if c==0:ax.set_ylabel('Bright-field limit')
            if r==1:ax.set_xlabel('Cycles per field')
    f.text(.045,.057,'White rings mark the bright-field limit. The cyan line is the fixed dark-field maximum. Late change uses the difference image at 1,000 minus 200.',color=GRAY,size=9.5)
    save(f,'spectra')
def repairs():
    from readouts import white,PLAIN,edge_curve,BIN,T as true_intensity,TRUE
    geo=table('geometry').set_index('tag').loc[tags]
    q=geo.boundary.to_numpy()
    metrics=table('hybrids')
    originals=table('summary')
    f=canvas('Which frequencies account for the bright rim?',
             'Frozen synthetic fits at 1,000 updates   /   Only the listed complex Fourier coefficients change   /   The 12 measured edges have no true rim',8.7)
    legends(f,.856,[(BLUE,'-',None,'As fitted'),(PURPLE,'--',None,'Restore 37–60'),(ORANGE,'-',None,'Remove 83+'),(TEAL,'-',None,'Restore 83+')])
    mask=[('all','unchanged','As fitted',BLUE),('37-60','restore','Restore 37–60',PURPLE),
          ('83+','zero','Remove 83+',ORANGE),('83+','restore','Restore 83+',TEAL)]
    z=np.load(HERE/'results'/'pos+000_known'/'1000.npz')['object'].astype(complex)
    Z=fft2(z*np.vdot(z,TRUE)/np.vdot(z,z).real)
    for j,(band,repair,title,color) in enumerate(mask):
        test=Z.copy()
        if band!='all':
            sel=BIN>=83 if band=='83+' else (BIN>=37)&(BIN<=60)
            test[sel]=0 if repair=='zero' else fft2(TRUE)[sel]
        im=white(ifft2(test))
        ax=f.add_axes([.05+j*.23,.508,.211,.279])
        ax.imshow(im[10:140,7:137],cmap='gray',interpolation='nearest',vmin=0,vmax=1.8)
        ax.axis('off')
        sub=metrics[(metrics.gain=='known')&(metrics.tag=='pos+000')&(metrics.band==band)&(metrics.repair==repair)]
        ax.set_title(f'{title}    {sub.rim.iloc[0]:.1%}',color=color,size=11.3)
    f.text(.05,.464,'Same square at the original ring 2 angle, with known gains. The percentages average the 12 plain edges. White is 1.0 on a shared 0–1.8 scale.',size=9.6,color=GRAY)
    for col,arm in enumerate(arms):
        ax=f.add_axes([.082+.475*col,.133,.392,.247])
        ax.grid(axis='y',color=LINE)
        ax.set_title(arms[arm],size=12)
        for band,repair,name,clr in mask:
            data=metrics[(metrics.gain==arm)&(metrics.band==band)&(metrics.repair==repair)].set_index('tag')
            ax.plot(q,data.loc[tags,'rim'].to_numpy(),color=clr,ls='--' if band=='37-60' else '-',marker='s' if band=='37-60' else 'o',ms=5.5,lw=2)
        ax.set_ylim(0,.63);ax.set_yticks([0,.15,.3,.45,.6])
        ax.yaxis.set_major_formatter(PercentFormatter(1,0))
        ax.set_ylabel('Peak above white')
        ax.set_xlabel('Bright-field limit set by ring 2')
        ax.set_xticks(q,[f'{v:.1f}' for v in q])
    f.text(.05,.02,'Restoring a band inserts the true coefficients after global alignment. The nominal outer limit is 82.4 cycles. Only the synthetic chart supplies ground truth.',size=9.4,color=GRAY)
    save(f,'repairs')
def dims():
    s=table('summary');g=table('geometry').set_index('tag').loc[tags]
    b=table('bands')
    f=canvas('Rim height, fine detail and field scale answer different questions',
             'All five ring 2 positions   /   The target and the dark-field views are identical in all ten fits',8.6)
    legends(f,.854,[(BLUE,'-','o','Known, 1,000'),(BLUE,'--','o','Known, 200'),(ORANGE,'-','s','Learned, 1,000'),(ORANGE,'--','s','Learned, 200')])
    x=g.boundary.to_numpy()
    for j,(v,t,title,axis) in enumerate([('peak_plain',s,'Peak intensity above white','Overshoot'),('period_pixels',s,'Distance from peak to trough','Object pixels'),
                                     ('g9_rmse',s,'Error on the six finest bar patterns','Intensity RMSE'),
                                     ('rms_ratio',b[b.band=='37-60'],'Field amplitude in 37–60 cycles','RMS relative to truth')]):
        row,col=divmod(j,2)
        ax=f.add_axes([.083+.474*col,.527-.384*row,.385,.234])
        ax.grid(axis='y',color=LINE)
        ax.set_title(title,size=11.7)
        for arm,marker in zip(arms,['o','s']):
            for n in [200,1000]:
                y=values(t,arm,v,n)
                if v=='period_pixels':y=y/2
                ax.plot(x,y,marker=marker,ms=5.7,lw=2,color=cols[arm],ls='--' if n==200 else '-',alpha=.68 if n==200 else 1,mfc='white' if n==200 else cols[arm])
        if j==0:ax.yaxis.set_major_formatter(PercentFormatter(1,0));ax.set_ylim(.25,.60)
        if j==1:ax.set_ylim(10,18)
        if j==3:ax.axhline(1,color=GRAY,ls=':',lw=1.5)
        ax.set_xticks(x,[f'{v:.1f}' for v in x])
        ax.set_ylabel(axis)
        if row==1:ax.set_xlabel('Bright-field limit in cycles per July field')
    f.text(.05,.035,'The distance between extrema is a spatial measurement. The RMS ratio compares the energy scale of complex coefficients after global alignment.',size=9.6,color=GRAY)
    save(f,'detail')
if __name__=='__main__':
    overview();spectra();repairs();dims()
