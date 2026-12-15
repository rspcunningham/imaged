from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter
import matplotlib as mpl
navy='#142F46'; cin='#bf4a1b';teal='#007678';gold='#925f94';gray='#536c81'; grid='#dce6ec'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.labelcolor':gray,'text.color':navy,
    'xtick.color':gray,'ytick.color':gray,'axes.spines.top':False,'axes.spines.left':False,
    'axes.spines.right':False,'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0,
    'svg.fonttype':'none','svg.hashsalt':'source'})
def common(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y',lw=.65,c=grid)
    ax.tick_params(labelsize=10,pad=6)
def save(fig,name):
    fig.savefig(name+'.png',dpi=175)
    fig.savefig(name+'.svg',metadata={'Date':None})
    plt.close(fig)
d=pd.read_csv('tables/fold0.csv')
probe=pd.read_csv('tables/probe.csv').query("part=='test'")
vals=probe[probe.step==1000].groupby(['removed','ring'])['mean'].mean().unstack()
vals['Pooled']=probe[probe.step==1000].groupby('removed')['mean'].mean()
pct=100*(vals/vals.loc[0]-1)
pct.to_csv('tables/heldout_by_ring.csv')
fig=plt.figure(figsize=(12.9,6.2))
fig.text(.042,.923,'Why does the bright rim grow?',fontsize=20,weight='bold')
fig.text(.042,.856,'July resolution chart   /   Per-LED backgrounds   /   Ring 3 excluded   /   Three previously selected edges',fontsize=11.5,c=gray)
a,b=fig.add_axes([.088,.24,.376,.462]),fig.add_axes([.565,.24,.385,.462])
for ax in [a,b]:common(ax)
for ax,heading,sub in [(a,'Freeze the outer LED gains','Fold 0   ·   Peak above the white reference'),(b,'Weaken the rim in the fitted object','All four folds   ·   Change in held-out edge loss at step 1,000')]:
    ax.text(0,1.165,heading,transform=ax.transAxes,size=13,weight='bold')
    ax.text(0,1.052,sub,transform=ax.transAxes,size=10.5,c=gray)
for tag,lab,col in [('original','Gains free',cin),('locked','Fixed from step 200',teal),('release','Released at step 400',gold)]:
    q=d[d.branch==tag].sort_values('step')
    a.plot(q.step,q.overshoot*100,label=lab,color=col,lw=2.6,ls='--' if tag=='release' else '-')
    a.scatter(q.step.iloc[-1],100*q.overshoot.iloc[-1],color=col,edgecolors='white',zorder=4,s=45)
a.set_xlim(195,510);a.set_ylim(32,52)
a.set_xticks([200,250,300,350,400,450,500])
a.set_yticks([32,36,40,44,48,52]);a.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:.0f}%'))
a.set_xlabel('Optimizer updates',labelpad=9)
a.axvline(400,c=gray,ls=':',lw=1)
a.legend(fontsize=9.6,loc='upper left',frameon=False,borderaxespad=.1)
y=pct.loc[.5]
b.set_ylim(-2.4,8.8)
b.set_yticks([-2,0,2,4,6,8])
b.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}%'))
b.bar(range(6),y,color=[cin if val>0 else teal for val in y[:5]]+[navy],width=.64)
b.axhline(0,c=gray,lw=.85)
b.set_xticks(range(6),['1','2','4','5','6','All'])
b.set_xlabel('Illumination ring',labelpad=9)
for j,val in enumerate(y):
    b.text(j,val+(.17 if val>0 else -.16),f'{val:+.1f}%',ha='center',va='bottom' if val>0 else 'top',fontsize=10.3,weight='bold')
fig.text(.042,.10,'Left, only training gains on rings 4–6 are frozen. Both branches retain the same optimizer history at the split.',fontsize=10.5,c=gray)
fig.text(.042,.056,'Right, reduce half the excess field amplitude above white in three narrow strips, at fixed phase. Positive values mean prediction got worse.',fontsize=10.5,c=gray)
save(fig,'edge-test')

f=plt.figure(figsize=(12.9,6.4))
f.text(.042,.93,'What changes as the optimizer keeps fitting?',size=19,weight='bold')
f.text(.042,.861,'Same physical chart in all four folds   /   Thin lines show each fold   /   Thick lines are fold means',size=11.3,c=gray)
df=pd.read_csv('tables/original.csv')
for pos,title,keys,ylabel in [(.095,'Bright rim and dark trough',['overshoot','undershoot'],'Deviation from white'),(.573,'Fitted relative gains',['ratio4','ratio5','ratio6'],'Gain / mean gain of center and rings 1–2')]:
    a=f.add_axes([pos,.22,.375,.52])
    common(a)
    a.set_title(title,loc='left',fontsize=13,weight='bold',pad=15)
    a.set_xlim(200,1000);a.set_xticks([200,400,600,800,1000])
    a.set_xlabel('Optimizer updates',labelpad=8)
    a.set_ylabel(ylabel,labelpad=7)
    for i,key in enumerate(keys):
        col=[cin,teal,gold][i]
        for _,g in df[df.step>=200].groupby('fold'):a.plot(g.step,g[key],color=col,alpha=.25,lw=.95)
        v=df[df.step>=200].groupby('step')[key].mean()
        a.plot(v.index,v,color=col,lw=2.5,label={'overshoot':'Peak above white','undershoot':'Trough below white'}.get(key,'Ring '+key[-1]))
    if pos<.5:
        a.yaxis.set_major_formatter(FuncFormatter(lambda y,_:f'{100*y:.0f}%'))
        a.legend(loc='upper left',fontsize=10,frameon=False)
    else:
        a.set_ylim(bottom=.0)
        a.legend(loc='lower left',ncol=3,fontsize=10,frameon=False,handlelength=1.5)
f.text(.042,.058,'The white level is the mean intensity in the reference patch at each step. The relative gains remove one common brightness scale.',fontsize=10.7,c=gray)
save(f,'drift')
