from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import NullLocator
D=Path(__file__).resolve().parent
p=pd.read_csv(D/'gain_profile.csv').query('step==1000 and training')
s=p.query('arm=="geometry" and fold==0')
q=p.query('arm=="paired" and gain_saved<.01').sort_values('fold')
assert len(s)==18 and len(q)==4
ink,gray,blue,orange,green='#122d43','#4c6376','#226595','#bc4428','#00766d'
plt.rcParams.update({'font.size':10,'text.color':ink,'axes.titlecolor':ink,'axes.labelcolor':gray,
 'xtick.color':gray,'ytick.color':gray,'axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.left':False,
 'axes.spines.right':False,'xtick.major.size':0,'ytick.major.size':0,'xtick.major.pad':8,'ytick.major.pad':6,
 'axes.axisbelow':True,'grid.color':'#e1e8ed'})
fig=plt.figure(figsize=(11.8,4.65))
def txt(x,y,t,**kw):fig.text(x,y,t,va='top',**kw)
txt(.041,.966,'What happened to the ring 4 gains?',size=17.5,weight='bold')
txt(.041,.886,'July   /   1,000 updates   /   Gains relative to the bright-field geometric mean   /   Ring 3 excluded',size=10.5,color=gray)
a=fig.add_axes([.081,.24,.388,.445]); b=fig.add_axes([.596,.24,.361,.445])
txt(.041,.79,'A    Geometry sets only the ring mean',weight='bold',size=12.2)
txt(.54,.79,'B    The chart constraint drives one gain down',weight='bold',size=12.2)
x=np.array([int(f[-2:]) for f in s.led])
a.set_yscale('log')
a.set_yticks([.1,.2,.5,1,2,5],['0.1','0.2','0.5','1','2','5'])
a.yaxis.set_minor_locator(NullLocator())
a.grid(axis='y')
a.axhline(np.exp(np.mean(np.log(s.gain_saved))),color=gray,lw=1.2,ls='--')
a.text(.4,1.05,'Ring mean 0.930',color=gray,fontsize=9,va='bottom')
a.plot(x,s.gain_saved,color=blue,lw=1.3,alpha=.65)
a.scatter(x,s.gain_saved,color=blue,zorder=5,s=29)
a.set(xlim=(0,24),ylim=(.090,9),xticks=[1,3,6,9,12,15,18,21,23])
a.set_xlabel('LED number around ring 4 in split 0',labelpad=8)
a.text(3.85,.153,'0.157',ha='left',va='center',weight='bold',color=blue,fontsize=9.5)
a.text(16.0,5.7,'5.54',ha='left',va='center',weight='bold',color=blue,fontsize=9.5)
b.set_xscale('log')
b.set_xlim(4e-7,2.1)
b.set_xticks([1e-6,1e-4,1e-2,1],['0.000001','0.0001','0.01','1'])
b.xaxis.set_minor_locator(NullLocator())
y=np.arange(4)[::-1]
b.grid(axis='x')
b.hlines(y,q.gain_saved,q.gain_opt,color='#b9cbd5',lw=2)
b.scatter(q.gain_saved,y,s=45,color=orange,zorder=5)
b.scatter(q.gain_opt,y,s=45,color=green,zorder=5)
for yy,g in zip(y,q.gain_opt):b.text(g*1.45,yy,f'{g:.3f}',color=green,va='center',fontsize=9.5,weight='bold')
b.set(xlim=(4e-7,2.1),ylim=(-.43,3.8))
b.set_yticks(y,[f'Split {r.fold}   /   {r.led}' for r in q.itertuples()],fontsize=9)
b.text(1e-6,3.55,'Saved gain',color=orange,weight='bold',size=9.6)
b.text(.012,3.55,'Best fit to that view',color=green,weight='bold',size=9.6)
b.set_xlabel('Relative gain on a log scale',labelpad=8)
txt(.041,.056,'Each teal dot refits just that LED’s gain and constant background, keeping the reconstructed object and pupil fixed.',color=gray,size=9.8)
fig.savefig(D/'gains.png',dpi=170)
