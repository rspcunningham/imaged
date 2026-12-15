"""Plot comparisons after dropping the acquisition block labelled 03."""
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE=Path(__file__).resolve().parent
INK, SUB, GRID = '#17283f','#4d6175','#dbe2e8'
TEAL, ORANGE, GRAY = '#006a78','#c3481f','#738098'
mpl.rcParams.update({'font.size':11,'axes.labelcolor':INK,'text.color':INK,
                     'axes.titleweight':'bold','axes.edgecolor':GRID,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False,'ytick.color':SUB,
                     'xtick.color':SUB,'xtick.major.size':0,'ytick.major.size':0,'font.family':'DejaVu Sans'})


def main():
    scores=pd.read_csv(HERE/'models.csv').set_index('mode')
    df=pd.read_csv(HERE/'paired_views.csv')
    fold=df.groupby(['fold','mode']).amplitude_mse.mean().unstack()*1e3
    ring=df.groupby(['ring','mode']).amplitude_mse.mean().unstack()*1e3
    n=df.filename.nunique()
    assert set(ring.index)=={1,2,4,5,6}
    names=['No offset','Per ring','Per LED']
    modes=['zero','ring','learned']
    fig=plt.figure(figsize=(11.8,5.45),facecolor='white')
    fig.text(.045,.916,'Held-out prediction after excluding ring 3',size=19,weight='bold')
    fig.text(.045,.845,f'July target   /   97 training views per fit   /   {n} distinct test views   /   Gain and offset calibrated on separate pixels',color=SUB,size=11.5)
    left=fig.add_axes([.145,.455,.285,.255])
    left.set_title('Mean prediction error',loc='left',pad=13,size=12)
    vals=scores.loc[modes,'amplitude_mse'].to_numpy()*1000
    left.barh([2,1,0],vals,height=.58,color=[GRAY,TEAL,ORANGE])
    left.set_yticks([2,1,0],names)
    left.set_xticks([])
    left.set_xlim(0,1.29*vals.max())
    left.spines['bottom'].set_visible(False)
    for i,v in enumerate(vals):
        left.text(v+.03*max(vals),2-i,f'{v:.4f}',va='center',weight='bold',size=11)
    left.set_xlabel('Amplitude MSE × 1,000  ·  lower is better',fontsize=10,color=SUB,labelpad=6)
    w=df.pivot(index='filename',columns='mode',values='amplitude_mse')
    count=int((w.learned < w.ring).sum())
    fig.text(.045,.263,f'{count} of {n} views',fontsize=18,weight='bold',color=ORANGE)
    fig.text(.045,.202,'had lower error with one offset per LED',fontsize=11.2)
    fig.text(.045,.149,'than with one shared offset per ring.',fontsize=11.2)
    right=fig.add_axes([.574,.125,.381,.605])
    right.set_title('Change in error from per-ring to per-LED offsets',loc='left',size=11.4,pad=11)
    pooled=(scores.loc['learned','amplitude_mse']/scores.loc['ring','amplitude_mse']-1)*100
    rows=[('All views',pooled,0)]
    for j,x in enumerate([fold,ring]):
        for i,row in x.iterrows():
            rows.append((('Fold ' if j==0 else 'Ring ')+str(i),100*(row.learned/row.ring-1),j+1))
    v=np.array([x[1] for x in rows])
    y=-np.arange(len(v))-.44*np.array([x[2] for x in rows])
    bound=max(np.max(abs(v)),1.)
    right.set_xlim(min(0,min(v))-.39*bound,max(0,max(v))+.39*bound)
    right.set_ylim(y[-1]-.6,.65)
    right.axvline(0,color=SUB,lw=1)
    for k,(name,val,group) in enumerate(rows):
        col=ORANGE if val<0 else TEAL
        right.plot([0,val],[y[k],y[k]],lw=3,c=col,solid_capstyle='round')
        right.scatter([val],[y[k]],s=54 if k==0 else 32,c=col,zorder=3)
        right.text(val+np.sign(val)*bound*.06,y[k],f'{val:+.1f}%',ha='right' if val<0 else 'left',
                   va='center',weight='bold' if k==0 else 'normal',size=10.5,color=col)
    for i in [1,1+len(fold)]:
        right.axhline((y[i-1]+y[i])/2,color=GRID,lw=.95)
    right.set_yticks(y,[x[0] for x in rows])
    right.set_xticks([])
    right.spines['bottom'].set_visible(False)
    fig.text(.045,.04,'One crop and overlapping training sets. Each LED contributes equally to the overall error.',color=SUB,size=10.3)
    fig.text(.607,.04,'Negative values favor per-LED offsets.',color=SUB,size=10.3)
    fig.savefig(HERE/'prediction.png',dpi=165)
    plt.close(fig)


if __name__=='__main__':
    main()
