"""Draw per-LED errors and the per-ring means. CSV losses are unscaled."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

HERE=Path(__file__).resolve().parent
navy='#12283C'
gray='#485D6D'
rule='#CDD7DD'
grid='#E0E7EB'
blue='#006589'
orange='#C44612'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':navy,
                     'axes.labelcolor':navy,'xtick.color':gray,'ytick.color':gray,
                     'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,
                     'axes.edgecolor':rule,'xtick.major.size':0,'ytick.major.size':0,
                     'svg.fonttype':'none','svg.hashsalt':'ImAGeD-rings'})

def main():
    df=pd.read_csv(HERE/'by_led.csv')
    s=pd.read_csv(HERE/'by_ring.csv').set_index('ring')
    assert set(df.ring)=={0,1,2,4,5,6}
    fig=plt.figure(figsize=(12.4,8.55),facecolor='white')
    def txt(x,y,st,size=11,weight='normal',col=navy,align='left'):
        fig.text(x,y,st,fontsize=size,fontweight=weight,color=col,ha=align,va='center')
    def line(l,r,y,color=rule,wt=.8):
        fig.add_artist(Line2D([l,r],[y,y],lw=wt,c=color,transform=fig.transFigure))
    txt(.039,.950,'Training and held-out loss by illumination ring',21,'bold')
    txt(.040,.903,'Per-LED background model   /   Ring 3 excluded   /   Four folds   /   Amplitude MSE × 1,000',12,col=gray)
    txt(.040,.835,'Ring',11,'bold')
    txt(.160,.835,'LED index within ring',11,'bold')
    def key(x,label,c,marker,style):
        fig.add_artist(Line2D([x,x+.018,x+.036],[.835]*3,marker=marker,markevery=[1],lw=1.75,
                              linestyle=style,ms=6,mec='white',mew=.65,c=c,transform=fig.transFigure))
        txt(x+.045,.835,label,11,'bold',c)
    key(.412,'Training',blue,'s',(0,(4,2)))
    key(.540,'Held out',orange,'o','-')
    xt,xh,xd=.744,.846,.940
    txt(xt,.849,'Training',10.5,'bold',blue,'center')
    txt(xt,.824,'mean',10.5,'normal',blue,'center')
    txt(xh,.849,'Held-out',10.5,'bold',orange,'center')
    txt(xh,.824,'mean',10.5,'normal',orange,'center')
    txt(xd,.835,'Gap',11,'bold',navy,'center')
    line(.039,.969,.803,navy,1.05)
    scales={1:(4,2),2:(11,5),4:(.78,.35),5:(.28,.125),6:(.116,.05)}
    steps={1:1,2:1,4:2,5:3,6:4}
    for i,r in enumerate([1,2,4,5,6]):
        h=df[df.ring==r].sort_values('led')
        top=.803-.133*i
        row=top-.0665
        c=s.loc[r]
        txt(.041,row+.010,str(r),17,'bold')
        txt(.041,row-.019,f'{len(h)} LEDs',9.5,col=gray)
        a=fig.add_axes([.159,top-.096,.489,.081])
        maxy,mid=scales[r]
        a.set_ylim(0,maxy)
        a.set_yticks([0,mid,mid*2])
        a.yaxis.set_major_formatter(FuncFormatter(lambda x,_: f'{x:g}'))
        a.set_xlim(-.35,len(h)-.65)
        ticks=list(range(0,len(h),steps[r]))
        if ticks[-1]!=len(h)-1:
            ticks[-1]=len(h)-1
        a.set_xticks(ticks)
        a.tick_params(axis='x',pad=4,labelsize=9.3)
        a.tick_params(axis='y',pad=7,labelsize=9.2)
        a.set_axisbelow(True)
        a.grid(axis='y',color=grid,lw=.8)
        # Plot the two values at the actual zero-based LED number.
        a.plot(h.led,h.training_mse*1000,color=blue,lw=1.45,ls=(0,(4,2)),marker='s',
               ms=5.45 if r<4 else 4.65,mec='white',mew=.5,clip_on=False)
        a.plot(h.led,h.held_out_mse*1000,color=orange,lw=1.5,marker='o',
               ms=5.35 if r<4 else 4.5,mec='white',mew=.53,clip_on=False)
        txt(xt,row,f'{1000*c.training_mse:.4f}',12.7,'bold',blue,'center')
        txt(xh,row,f'{1000*c.held_out_mse:.4f}',12.7,'bold',orange,'center')
        txt(xd,row,f'{c.percent_difference:+.1f}%',12,'normal',navy,'center')
        line(.039,.969,top-.133,rule if i<4 else navy,.65 if i<4 else 1.05)
    txt(.040,.103,'Each LED was used for training in three folds and held out once. Each row has its own vertical scale.',10.7,col=gray)
    txt(.040,.071,'Training uses all pixels. Held-out loss uses separate pixels for calibration and scoring. Gap is relative to the training mean.',10.5,col=gray)
    txt(.040,.039,f'Center LED (ring 0) was always in training. Its mean loss was {s.loc[0,"training_mse"]*1000:.4f} on this scale.',10.5,col=gray)
    fig.savefig(HERE/'loss-by-ring.png',dpi=210)
    fig.savefig(HERE/'loss-by-ring.svg',metadata={'Date':None})
    plt.close(fig)

if __name__=='__main__':
    main()
