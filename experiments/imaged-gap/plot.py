from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

root=Path(__file__).resolve().parent
df=pd.read_csv(root/'per_led.csv')
stats=pd.read_csv(root/'summary.csv').query("subset=='all'").set_index('method')
orange='#C24514'; blue='#156186'; text='#102944'; sub='#485E72'; grid='#D6DFE4'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.left':False,
                     'axes.spines.bottom':False,'axes.spines.right':False,'text.color':text,'ytick.color':sub,
                     'ytick.major.size':0,'xtick.major.size':0,'svg.fonttype':'none'})
fig=plt.figure(figsize=(12.7,7.5),facecolor='white')
def txt(x,y,s,size=11,c=text,bold=False,align='left'):
    fig.text(x,y,s,fontsize=size,color=c,weight='bold' if bold else 'normal',ha=align,va='center')
def key(x,y,s,c):
    fig.add_artist(Line2D([x],[y],marker='o',ms=7,color=c,transform=fig.transFigure))
    txt(x+.013,y,s,10.5,c,True)
txt(.037,.944,'What changes when the same LED is held out?',20,bold=True)
txt(.038,.888,'Each dot is one image. Positive values mean higher loss when held out.',11.5,sub)
key(.686,.889,'Fold 1',orange)
key(.793,.889,'Other three folds',blue)
rows=['original','scale_only','matched']
titles=['Original figure','Common scale','Matched scoring']
notes=['Fold-specific scale','Original pixel rules','Common scale, masks\nand calibration rule']
left=.229; width=.596
c1,c2=.872,.953
txt(c1,.822,'Median',10.3,sub,True,'center')
txt(c2,.822,'Higher',10.3,sub,True,'center')
txt(c2,.8,'loss',10.3,sub,True,'center')
for i,method in enumerate(rows):
    d=df[df.method==method].sort_values(['ring','led']).reset_index(drop=True)
    stat=stats.loc[method]
    top=.779-.216*i
    ax=fig.add_axes([left,top-.182,width,.182])
    bounds=np.r_[0,d.groupby('ring').size().cumsum().values]-.5
    for j,(x1,x2) in enumerate(zip(bounds[:-1],bounds[1:])):
        if j%2==1:ax.axvspan(x1,x2,color='#F0F4F7',zorder=-3,lw=0)
        if i==0:
            ax.text((x1+x2)/2,141,f'Ring {sorted(d.ring.unique())[j]}',fontsize=10.5,ha='center',va='bottom',weight='bold',color=text)
        if j>0:ax.axvline(x1,lw=.8,c=grid,zorder=-2)
    for f,c in [(False,blue),(True,orange)]:
        z=d[(d.held_out_fold==1)==f]
        ax.scatter(z.index,z.pct,s=19 if f else 14,edgecolors='none',color=c,alpha=1,zorder=3)
    ax.set_ylim(-46,130)
    ax.set_xlim(-.5,127.5)
    ax.set_xticks([])
    ax.set_yticks([-40,0,40,80,120])
    ax.tick_params(axis='y',labelsize=9.7)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:+.0f}%' if x else '0%'))
    ax.grid(axis='y',color=grid,lw=.6)
    ax.axhline(0,color=sub,lw=1,zorder=1)
    mid=top-.091
    txt(.037,mid+.016,titles[i],12.2,text,True)
    txt(.037,mid-.022-(.007 if i==2 else 0),notes[i],10,sub)
    txt(c1,mid,f'{stat.median_pct:+.1f}%',13.5,text,True,'center')
    txt(c2,mid,f'{int(stat.worse)}',13.5,text,True,'center')
    txt(c2,mid-.03,'of 128',9.4,sub,False,'center')
txt(.038,.108,'Dots follow LED index within each ring. Each image was held out once and used in three training fits.',10.6,sub)
txt(.038,.068,'All panels use the same saved per-LED fits with ring 3 excluded. The common scale uses the center LED in every fold.',10.6,sub)
fig.savefig(root/'gaps.png',dpi=185)
fig.savefig(root/'gaps.svg',metadata={'Date':None})
