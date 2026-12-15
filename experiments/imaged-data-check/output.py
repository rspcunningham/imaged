"""Paired comparison of the two saved training runs on matched crops."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
D=Path(__file__).resolve().parent
data=pd.read_csv(D/'scene_errors.csv')
assert data.pair.nunique()==192
g=data.groupby(['scope','step','method','split'])[['sse','n']].sum()
g['rmse']=(g.sse/g.n)**.5
assert (g.loc['all'].n==9155).all() and (g.loc['early'].n==1893).all()
g.to_csv(D/'summary.csv')
print(g.round(6))
final=data[data.scope=='all']
order=[('cnn','seen'),('cnn','fresh'),('transformer','seen'),('transformer','fresh')]
Z=final.pivot(index=['family','pair'],columns=['method','split'],values=['sse','n']).sort_index()
assert (Z.groupby(level=0).size()==24).all()
n=Z.n[order].values
assert np.all(n==n[:,:1])
s=Z.sse[order].values
rng=np.random.default_rng(778)
# Sample whole matched scene pairs, keeping 24 pairs per family.
weight=rng.multinomial(24,np.ones(24)/24,size=(10000,8)).reshape(10000,192)
def compute(c):
    a,b,x,y=np.sqrt((c@s)/(c@n)).T
    return dict(cnn_seen=a,cnn_fresh=b,transformer_seen=x,transformer_fresh=y,
                cnn_generalization=b-a,transformer_generalization=y-x,seen_gap=x-a,
                fresh_gap=y-b,extra_gap=(y-b)-(x-a))
est=compute(np.ones((1,192)))
boot=compute(weight)
ci=pd.DataFrame([dict(quantity=k,estimate=x[0],low=np.quantile(boot[k],.025),high=np.quantile(boot[k],.975)) for k,x in est.items()]).set_index('quantity')
ci.to_csv(D/'intervals.csv')
print(ci.round(6).to_string())
ink='#14334b';muted='#516a7c';color={'cnn':'#165f9f','transformer':'#007966'}
plt.rcParams.update({'font.size':11,'text.color':ink,'axes.labelcolor':muted,'axes.titlecolor':ink,'xtick.color':muted,
                     'ytick.color':muted,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0})
fig=plt.figure(figsize=(12.3,5.35))
fig.text(.025,.918,'How much does error change on new scenes?',fontsize=18,weight='bold')
fig.text(.025,.852,'Both models received the same measurement crops. Lower amplitude error is better.',fontsize=11.5,color=muted)
ax=fig.add_axes([.082,.24,.392,.45])
ax.set_title('Same 1,893 crops across training',pad=18,weight='bold',fontsize=12.5)
ax.set_axisbelow(True)
ax.grid(axis='y',color='#d9e4ed')
for k,label in [('cnn','CNN'),('transformer','Transformer')]:
    for sp in ['seen','fresh']:
        y=g.loc['early'].xs((k,sp),level=('method','split')).rmse
        ax.plot(y.index/1000,y.values*1000,color=color[k],lw=2,linestyle='-' if sp=='seen' else '--',
                marker='o' if sp=='seen' else 's',mfc=color[k] if sp=='seen' else 'white',ms=6 if sp=='seen' else 4.6)
ax.set_xlabel('Training updates',labelpad=9)
ax.set_ylabel('Amplitude RMSE',labelpad=8)
ax.set_xticks([2,4,6,8,10],[f'{x},000' for x in (2,4,6,8,10)])
ax.set_yticks([50,55,60,65,70,75],[f'{x/1000:.3f}' for x in (50,55,60,65,70,75)])
ax.set_ylim(46,79)
ax.legend(handles=[Line2D([],[],lw=2,marker='o',color=muted,label='Training crops'),
                   Line2D([],[],lw=2,ls='--',marker='s',mfc='white',color=muted,label='Fresh scenes')],
          frameon=False,ncol=2,bbox_to_anchor=(0.5,1.04),loc='upper center',fontsize=10)
bx=fig.add_axes([.595,.24,.38,.45])
bx.set_title('Final checkpoint on 9,155 crops per set',pad=18,weight='bold',fontsize=12.5)
bx.grid(axis='x',color='#d9e4ed');bx.set_axisbelow(True)
for key,y in zip(['transformer_seen','transformer_fresh','cnn_seen','cnn_fresh'],[3.2,2.45,1.1,.35]):
    line=ci.loc[key]
    col=color[key.split('_')[0]]
    bx.errorbar(line.estimate,y,xerr=[[line.estimate-line.low],[line.high-line.estimate]],fmt='o' if key.endswith('seen') else 's',color=col,ms=7,mfc=col if key.endswith('seen') else 'white',capsize=4,lw=2.3)
    bx.text(line.high+.00085,y,f'{line.estimate:.4f}',ha='left',va='center',color=col,weight='bold',fontsize=10.5)
bx.set_yticks([3.2,2.45,1.1,.35],['Training','Fresh','Training','Fresh'])
bx.set_ylim(-.1,3.95)
bx.set_xlim(.044,.073)
bx.set_xticks([.045,.05,.055,.06,.065,.07])
bx.text(.044,3.7,'Transformer',color=color['transformer'],weight='bold')
bx.text(.044,1.6,'CNN',color=color['cnn'],weight='bold')
bx.set_xlabel('Amplitude RMSE',labelpad=9)
fig.text(.025,.072,'The early crops were all seen by update 2,000. The final comparison includes crops from the full run.',fontsize=10.4,color=muted)
fig.text(.025,.03,'Whiskers show 95% bootstrap intervals over 192 matched scene pairs. They do not include variation across training runs.',fontsize=10.4,color=muted)
fig.savefig(D.parent/'One-pass-generalization.png',dpi=115)
