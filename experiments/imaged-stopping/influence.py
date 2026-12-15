"""Score the sensitivity to individual exposures without refitting the object."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from figures import plt,finish,title,BLUE,RED,NAVY,SLATE,MUTED,GRID,ypc

def influence(path):
    controls=pd.read_csv(path/'controls.csv')
    v=controls.pivot(index='filename',columns='step',values='mse')
    ring=controls.drop_duplicates('filename').set_index('filename').ring
    q=pd.read_csv(path/'neighbors.csv').set_index('filename')
    assert v.shape==(128,53)
    best=v.mean().idxmin()
    omit=(v.sum()-v)/(len(v)-1)
    out=pd.DataFrame(dict(ring=ring,step200=v[200],step1000=v[1000],best_pooled=v[best],
        per_led_min=v.min(axis=1),per_led_step=v.idxmin(axis=1),neighbor=q.pair1,uncalibrated=q.uncalibrated_pair1,
        late_change=v[1000]-v[200],step_if_omitted=omit.idxmin(axis=1),
        pct_if_omitted=100*(omit[1000]/omit[200]-1)))
    out.sort_values('late_change').to_csv(path/'influence.csv')
    print('Two adjacent images vs reconstruction, by comparator')
    for key in ['step200','best_pooled','step1000','per_led_min']:
        print(key, (out.neighbor<out[key]).sum(), 'pooled difference in %',round(100*(out.neighbor.mean()/out[key].mean()-1),3),
            'uncalibrated wins', (out.uncalibrated<out[key]).sum())
    print('Minimizing step if one LED omitted',out.step_if_omitted.value_counts().sort_index().to_dict())
    # Change relative to fixed 200, ranking views by absolute influence.
    u=out.reindex(out.late_change.abs().sort_values(ascending=False).index)
    print('Largest absolute changes in loss, in units of 0.001')
    print((u[['step200','step1000','late_change']].head(8)*1000).round(5).to_string())
    rows=[]
    for n in [0,1,2,3,5,10]:
        t=u.iloc[n:]
        rows.append(dict(excluded=n,removed=' '.join(u.index[:n]),step200=t.step200.mean(),step1000=t.step1000.mean(),
             pct=100*(t.step1000.mean()/t.step200.mean()-1),best=v.loc[t.index].mean().idxmin()))
    pd.DataFrame(rows).to_csv(path/'sensitivity.csv',index=False)
    print(pd.DataFrame(rows).drop(columns=['removed']).to_string(index=False))
    return q.join(out[['step200','step1000','per_led_min']])

def draw(t,out):
    fig=plt.figure(figsize=(12.4,6.2),facecolor='white')
    title(fig,'How much do the nearest training images explain?',
          '128 test LEDs  /  One chart  /  The image average and the reconstruction get the same calibration pixels unless marked otherwise')
    a=fig.add_axes([.215,.24,.255,.515]); b=fig.add_axes([.576,.24,.379,.515])
    a.set_title('Mean prediction loss',loc='left',pad=14)
    b.set_title('Nearest pair vs. 200 updates, by LED',loc='left',pad=14)
    keys=['pair1','uncalibrated_pair1','pair2','pair3','ring_mean','step200','step1000']
    labels=['Nearest pair','Nearest, uncalibrated','Two spacings away','Three spacings away','All training LEDs on ring','Reconstruction, 200','Reconstruction, 1,000']
    vals=t[keys].mean()*1000
    ys=[0,1,2,3,4,5.5,6.5]
    a.barh(ys,vals,color=[BLUE,SLATE,SLATE,SLATE,SLATE,RED,RED],height=.68)
    for y,val in zip(ys,vals):
        a.text(val+.035,y,f'{val:.3f}',ha='left',va='center',size=10)
    a.set_yticks(ys,labels)
    a.set_xlim(0,vals.max()*1.25)
    a.set_ylim(7.05,-.6)
    a.set_xlabel('Amplitude MSE × 1,000',fontsize=10.5,labelpad=8,color=MUTED)
    a.xaxis.set_major_locator(MaxNLocator(nbins=5))
    a.set_axisbelow(True);a.grid(axis='x',color=GRID,lw=.65)
    b.axhline(0,c=NAVY,lw=1,ls='--')
    b.set_axisbelow(True);b.grid(axis='y',color=GRID,lw=.65)
    ypc(b)
    b.set_xlim(.5,5.5)
    b.set_xticks(range(1,6),['1','2','4','5','6'])
    b.set_xlabel('Illumination ring',fontsize=10.5,labelpad=8,color=MUTED)
    for i,(r,v) in enumerate(t.groupby('ring'),1):
        d=100*(v.pair1/v.step200-1)
        x=i+np.linspace(-.31,.31,len(d))
        b.scatter(x,d,c=np.where(d<0,BLUE,RED),s=19,alpha=.84,edgecolors='white',linewidths=.35)
        b.hlines(d.median(),i-.34,i+.34,lw=1.9,color=NAVY)
    for ax in [a,b]:ax.tick_params(labelsize=10,pad=6)
    fig.text(.04,.085,'Left, only the image predictor changes which neighbors it uses. The reconstruction keeps its original interleaved training angles.',color=MUTED,fontsize=10.2)
    fig.text(.04,.041,'Right, each dot shows the percentage change in loss from using the nearest pair instead of the reconstruction. A black line marks each ring median.',color=MUTED,fontsize=10.1)
    finish(fig,out,'neighbors')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    here=Path(__file__).resolve().parent
    p.add_argument('--tables',type=Path,default=here/'tables')
    p.add_argument('--out',type=Path,default=here)
    args=p.parse_args()
    draw(influence(args.tables),args.out)
