"""Recreate plots from saved curve tables only."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent;T=R/'tables'
NAVY='#152d41';GRAY='#566c79';TEAL='#007c71';BLUE='#286397';ORANGE='#b64823'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
 'axes.spines.left':False,'axes.spines.right':False,'axes.titleweight':'bold',
 'axes.titlelocation':'left','axes.titlepad':13,'axes.titlesize':11,'text.color':NAVY,
 'axes.titlecolor':NAVY,'xtick.color':GRAY,'ytick.color':GRAY,'axes.axisbelow':True,
 'ytick.major.size':0,'xtick.major.size':3,'axes.edgecolor':'#b4c3ca','axes.labelcolor':GRAY,
 'svg.fonttype':'none'})
g=pd.read_csv(T/'radial.csv')
g=g[g.loss=='sqrt'].copy()
a=pd.read_csv(T/'annular_pooled.csv')
a=a[(a.views=='All')&(a.step==1000)]
f=plt.figure(figsize=(12.6,7.85))
f.text(.045,.94,'The bright-field contribution falls sharply near 42 cycles',size=17,weight='bold')
f.text(.045,.9,'July chart   /   Original solver at 1,000 updates   /   Four splits, 97 fitted LEDs each   /   Ring 3 excluded   /   Pupil held fixed',size=10,color=GRAY)
for i,mode in enumerate(['amplitude','phase']):
 ax=f.add_axes([.085+.48*i,.54,.38,.26])
 ax.grid(axis='y',color='#dce5e9',lw=.7)
 ax.set_title(['A   Fractional-amplitude grating','B   Phase grating'][i])
 ax.axvspan(40,42.5,color='#a6bec7',alpha=.25,linewidth=0)
 ax.axvline(42.42,c=GRAY,ls=':',lw=1)
 for v,col,label in [('All',NAVY,'Total'),('BF',BLUE,'Bright-field'),('DF',ORANGE,'Dark-field')]:
    q=g[(g.coordinate==mode)&(g.views==v)&(g.q>=32)]
    ax.plot(q.q,q.fixed*1000,lw=2.3,marker='o',ms=3.6,color=col,label=label)
 ax.legend(frameon=False,fontsize=9,loc='upper right',ncol=1)
 ax.set(xlim=(31.5,81),ylim=(0,3.65),xticks=[32,38,42,46,50,56,65,75,80],xlabel='Nominal cycles across the 896-pixel field',ylabel='Squared sensitivity × 1,000')
f.text(.045,.411,'C   How much squared sensitivity can per-LED calibration absorb?',size=12,weight='bold')
f.text(.045,.375,'Each row compares fixed calibration with a local refit of gains and offsets. Bands refer to the existing complex object spectrum.',size=9.6,color=GRAY)
ax=f.add_axes([.306,.115,.618,.235])
keys=[('amplitude','grating'),('scale','26-36'),('scale','37-60'),('scale','61-82'),('scale','outer43'),('phase','37-60'),('scale','rim')]
labels=['Single 42-cycle amplitude grating','Rescale 26–36','Rescale 37–60','Rescale 61–82','Rescale 43–82','Rotate phase of 37–60','Edit the three bright rims locally']
vals=[(g[(g.coordinate==mode)&(g.views=='All')&(g.q==42)].drop_both if key=='grating'
       else a[(a.coordinate==mode)&(a.band==key)].drop_both).iat[0] for mode,key in keys]
ax.grid(axis='x',color='#dce5e9',lw=.7)
ax.set_yticks(np.arange(7),labels)
ax.set_xlim(0,83)
ax.barh(np.arange(7),vals,height=.59,color=[BLUE,TEAL,TEAL,TEAL,TEAL,BLUE,BLUE])
ax.invert_yaxis()
ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
for i,value in enumerate(vals):
    ax.text(value+1,i,f'{value:.2f}%' if value<1 else f'{value:.1f}%',va='center',weight='bold',size=9)
f.text(.045,.035,'A and B average four orientations and both quadratures under the original square-root loss. C shows the percentage removed from that direction alone.',size=9.2,color=GRAY)
f.savefig(R/'conditioning.png',dpi=180)
f.savefig(R/'conditioning.svg')
