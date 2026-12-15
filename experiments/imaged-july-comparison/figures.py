"""Camera measurements and chart intensities. All figure scales are shared within each panel."""
from pathlib import Path
from functools import lru_cache
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter,MaxNLocator
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parent
T=ROOT/'tables'
NAVY='#142D42';MUTED='#4B6271';ORANGE='#B74821';TEAL='#00786E'
PALETTE={'SN':ORANGE,'DS':TEAL,'SS':'#805597','DN':'#23649A'}
NAMES={'SN':'Sigmoid · original','DN':'Direct · original','SS':'Sigmoid · smooth','DS':'Direct · smooth'}
SHORT={'SN':'Original','DS':'Direct + smooth'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':NAVY,'axes.labelcolor':MUTED,
  'xtick.color':MUTED,'ytick.color':MUTED,'axes.edgecolor':'#B8C9D3','axes.spines.top':False,
  'axes.spines.right':False,'axes.spines.left':False,'axes.titlelocation':'left','axes.titleweight':'bold',
  'axes.titlepad':11,'axes.titlesize':11,'axes.titlecolor':NAVY,'xtick.major.size':3,'ytick.major.size':0,
  'axes.axisbelow':True,'lines.solid_capstyle':'round','svg.fonttype':'none'})
@lru_cache(maxsize=12)
def intensity(k,arm,n):
    with np.load(ROOT/'results'/f'fold{k}'/arm/f'{n:04}.npz') as f:
        z=f['object']
    im=abs(z.astype(complex))**2
    return im/im[648:832,416:596].mean()

def figure(w,h,title,sub):
    f=plt.figure(figsize=(w,h),facecolor='white')
    f.text(.045,1-.32/h,title,size=17,weight='bold')
    f.text(.045,1-.59/h,sub,color=MUTED,size=10)
    return f

def finish(f,path,svg=False):
    f.savefig(path.with_suffix('.png'),dpi=185,facecolor='white')
    if svg:f.savefig(path.with_suffix('.svg'),facecolor='white')
    plt.close(f)
def show(ax,im):
    ax.imshow(im,vmin=0,vmax=2,cmap='gray',interpolation='nearest')
    ax.set_axis_off()

def factorial(destination,step):
    s=pd.read_csv(T/'summary.csv')
    s=s[(s.fold==0)&(s.step==step)].set_index('arm')
    f=figure(12.4,6.32,'The same July chart, four ways to fit amplitude',
        f'Fold 0   /   {step:,} updates   /   97 training LEDs   /   Ring 3 excluded   /   Phase, pupil, gains and offsets fitted in every run')
    for j,arm in enumerate(['SN','DN','SS','DS']):
        x=.045+.231*j;w=.217
        f.text(x,.828,NAMES[arm],color=PALETTE[arm],size=12,weight='bold')
        f.text(x,.781,f"{s.loc[arm,'halo']:.1%} above white",size=11)
        im=intensity(0,arm,step)
        show(f.add_axes([x,.45,w,.311]),im[94:344,410:754])
        show(f.add_axes([x,.187,w,.244]),im[436:632,410:754])
        f.text(x,.14,f"Bar response   {s.loc[arm,'g9_median']:.3f}",size=9.6)
        f.text(x,.097,f"Bar error          {1000*s.loc[arm,'g9_outer']:.4f}",size=9.6)
    f.text(.045,.032,'Intensity from 0 to 2 × white. The halo score uses three edges. Bar error is held-out MSE × 1,000 on 27 outer LEDs in group 9.',color=MUTED,size=9.3)
    finish(f,destination/'factorial')

def comparisons(destination,step):
    s=pd.read_csv(T/'summary.csv')
    s=s[s.fold==0].set_index(['arm','step'])
    f=figure(11.7,7.44,'How the bright rims change during the July fit',
             'Fold 0   /   Identical crops and intensity scale   /   White patch at 50% gray   /   Percentages give the mean peak above white across three edges')
    for j,n in enumerate([200,500,step]):
        x=.045+.309*j;w=.292
        f.text(x,.862,f'{n:,} updates',size=12,weight='bold')
        for i,arm in enumerate(['SN','DS']):
            y=.477-.414*i
            f.text(x,y+.342,SHORT[arm],size=11.3,weight='bold',color=PALETTE[arm])
            f.text(x+w,y+.342,f"{s.loc[(arm,n),'halo']:.1%}",ha='right',weight='bold',size=11.3,color=PALETTE[arm])
            show(f.add_axes([x,y,w,.323]),intensity(0,arm,n)[104:624,88:828])
    f.text(.045,.014,'The original uses a sigmoid and nearest-neighbor start. The second row optimizes amplitude directly and caps and blurs only the starting image.',color=MUTED,size=9.2)
    finish(f,destination/'comparison')

def style(ax):
    ax.grid(axis='y',linewidth=.65,color='#DDE6EC')
    ax.tick_params(axis='both',labelsize=9,pad=5)
def overview(destination,step,folds):
    curve=pd.read_csv(T/'trajectories.csv')
    curve=curve[curve.fold.isin(folds)&(curve.tag.isin(['SN','DS']))&(curve.step>=50)&(curve.step<=step)]
    prof=pd.read_csv(T/'profiles.csv')
    prof=prof[prof.fold.isin(folds)&prof.arm.isin(['SN','DS'])&(prof.step==step)]
    p=pd.read_csv(T/'pairs.csv')
    p=p[p.fold.isin(folds)&(p.arm=='DS')&(p.step==step)]
    f=figure(11.7,7.65,'July chart  /  edge shape and unseen LED predictions',
         f'{len(folds)} angular split'+('s' if len(folds)>1 else '')+f' on one chart   /   {len(p)} distinct test LEDs   /   Each split fits 97 views and holds out 32   /   Ring 3 excluded')
    f.legend(handles=[Line2D([],[],color=PALETTE[a],label=SHORT[a],lw=2.7) for a in ['SN','DS']],
             loc='upper right',bbox_to_anchor=(.97,.984),ncol=2,frameon=False,columnspacing=1.3,handlelength=1.7)
    ax=f.add_axes([.083,.551,.38,.259]);bx=f.add_axes([.58,.551,.38,.259])
    ax.set_title('Mean peak above white');bx.set_title(f'Mean edge profile at {step:,} updates')
    for a in ['SN','DS']:
        t=curve[curve.tag==a].groupby('step').halo.agg(['mean','min','max'])
        t=t[t.index.isin([i for i in range(50,step+1,25)])]
        ax.fill_between(t.index,t['min']*100,t['max']*100,alpha=.13,color=PALETTE[a],lw=0)
        ax.plot(t.index,t['mean']*100,color=PALETTE[a],lw=2.5)
        ax.scatter([step],[100*t['mean'].iloc[-1]],c=PALETTE[a],s=22,zorder=4)
        pr=prof[prof.arm==a].groupby('delta').intensity.mean()
        bx.plot(pr.index,pr,color=PALETTE[a],lw=2.5)
    for chart in [ax,bx]:style(chart)
    ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.set_xlabel('Full-batch updates');ax.set_ylim(bottom=0)
    ax.set_xlim(40,step+10);ax.set_xticks([50,200,400,600,800,1000] if step==1000 else [50,100,150,200])
    bx.axhline(1,ls='--',lw=1,c='#8497A6');bx.axvline(0,ls=':',lw=1,c='#8497A6')
    bx.set(xlabel='Object pixels from edge',xlim=(-20,35),ylim=(0,None))
    bx.yaxis.set_major_locator(MaxNLocator(5))
    f.text(.045,.424,f'Change in held-out error at {step:,} updates',size=12,weight='bold')
    f.text(.045,.385,'One dot per LED. Left of zero favors direct + smooth. Percentages compare pooled losses. Diamonds show the median LED.',size=9.6,color=MUTED)
    for j,(key,name) in enumerate([('mse','Full field'),('edge','Edge regions'),('g9','Group 9 · outer LEDs')]):
        box=p if key!='g9' else p[p.ring>=4]
        delta=box[key+'_pct'].to_numpy()
        pooled=100*(box[key].sum()/box[key+'_ref'].sum()-1)
        x=.067+.311*j
        cx=f.add_axes([x,.15,.265,.126])
        cx.set_title(name+f'   {pooled:+.2f}%',fontsize=10.3,pad=7)
        cx.axvline(0,color='#6C8495',lw=1,ls='--',zorder=1)
        y=np.random.default_rng(137).uniform(.23,.95,len(delta))
        cx.scatter(delta,y,c=np.where(delta<0,TEAL,ORANGE),alpha=.7,s=13,lw=0,zorder=2)
        cx.scatter([np.median(delta)],[.055],c=NAVY,marker='D',s=26,zorder=3)
        cx.set_ylim(-.08,1);cx.set_yticks([])
        cx.xaxis.set_major_locator(MaxNLocator(4));cx.xaxis.set_major_formatter(PercentFormatter(100,decimals=1))
        cx.tick_params(axis='x',labelsize=8.5)
        f.text(x,.077,f'{np.sum(delta<0)} of {len(delta)} improved    /    median {np.median(delta):+.2f}%',size=9,color=MUTED)
    f.text(.045,.021,'Shading spans the splits. Profiles average three aligned strips per split. The full-field and local scores use separate pixels for LED calibration.',size=9,color=MUTED)
    finish(f,destination/'diagnostics',True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--step',type=int,default=1000)
    ap.add_argument('--out',type=Path,default=ROOT)
    ap.add_argument('--fold0',action='store_true')
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    factorial(args.out,args.step)
    if args.step==1000:comparisons(args.out,args.step)
    overview(args.out,args.step,[0] if args.fold0 else [0,1,2,3])
