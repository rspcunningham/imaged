"""Make editable, publication-sized learning curves from the summary tables."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator


HERE=Path(__file__).resolve().parent
NAVY='#142D43'; MUTED='#52667A'; BLUE='#006982'; RED='#BD4010'; GRID='#DBE3E9'
VIOLET='#73569A'; GREEN='#468442'; GOLD='#A16A05'; SLATE='#64798E'
mpl.rcParams.update({'font.size':11,'axes.titlesize':12,'axes.titleweight':'bold','text.color':NAVY,
 'axes.labelcolor':NAVY,'xtick.color':MUTED,'ytick.color':MUTED,'xtick.major.size':0,'ytick.major.size':0,
 'font.family':'DejaVu Sans','axes.spines.left':False,'axes.spines.top':False,'axes.spines.right':False,
 'axes.edgecolor':GRID,'svg.fonttype':'none','svg.hashsalt':'ImAGeD-stopping','lines.solid_capstyle':'round'})


def title(f,header,sub):
    f.text(.04,.935,header,fontsize=18,weight='bold')
    f.text(.04,.873,sub,color=MUTED,fontsize=11.4)

def finish(f,out,name):
    f.savefig(out/f'{name}.png',dpi=190)
    f.savefig(out/f'{name}.svg',metadata={'Date':None})
    plt.close(f)

def ypc(ax):
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y,_: f'{y:+.3g}%' if abs(y)>1.e-8 else '0%'))

def init(ax,header,lower=0):
    ax.set_xlim(lower,1000)
    ax.set_xticks(np.arange(lower,1001,200))
    ax.set_xlabel('Optimizer updates',fontsize=10.5,labelpad=7,color=MUTED)
    ax.tick_params(labelsize=10.2,pad=6)
    ax.set_title(header,loc='left',pad=13)
    ax.grid(axis='y',lw=.7,c=GRID)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.set_axisbelow(True)

def legend_above(ax,cols,fontsize=9):
    ax.legend(frameon=False,loc='lower left',bbox_to_anchor=(0.,1.),ncol=cols,fontsize=fontsize,
              borderpad=.15,borderaxespad=0.25,columnspacing=1.1,handlelength=1.65,handletextpad=.55)
    ax.title.set_visible(False)
    title=ax.get_title(loc='left')
    ax.set_title('',loc='left')
    ax.text(0,1.177,title,transform=ax.transAxes,ha='left',va='bottom',fontsize=12,weight='bold')

def relative(x):
    return 100*(x/x.loc[200]-1)

def learning(tab,out):
    d=pd.read_csv(tab/'curves.csv').set_index('step')
    q=pd.read_csv(tab/'controls_curve.csv').set_index('step')
    folds=pd.read_csv(tab/'folds.csv')
    n=folds.fold.nunique()
    f=plt.figure(figsize=(12.4,5.9),facecolor='white')
    title(f,'Training and held-out prediction over 1,000 updates',
         f'July resolution target  /  {n} folds  /  {32*n} held-out LED images  /  Per-LED backgrounds  /  Ring 3 excluded')
    a=f.add_axes([.082,.235,.39,.515])
    b=f.add_axes([.566,.235,.39,.515])
    init(a,'Prediction loss on matched pixels  ·  MSE × 1,000')
    init(b,'Change since step 200',200)
    a.plot(d.index,d.train*1000,c=BLUE,lw=2.3,label='Training views')
    a.plot(d.index,d.held*1000,c=RED,lw=2.4,label='Held-out views')
    a.plot(q.index,q.calibrated_interpolation*1000,c=SLATE,lw=1.9,ls=(0,(4,2)),label='Neighbor interpolation')
    a.axvline(200,c=MUTED,lw=1,ls=':')
    a.legend(frameon=False,fontsize=10,loc='upper right',borderaxespad=.25)
    a.set_ylim(bottom=q.calibrated_interpolation.iloc[0]*1000*.86)
    v=d.loc[200:]
    for _,t in folds.groupby('fold'):
        raw=t.set_index('step').loc[200:,'held']
        b.plot(raw.index,relative(raw),c='#DA8C6B',alpha=.54,lw=1.05,zorder=2)
    b.axhline(0,color=SLATE,lw=.95)
    b.plot(v.index,relative(v.held),c=RED,lw=2.6,label='Held-out mean',zorder=3)
    b.plot(v.index,relative(v.train),c=BLUE,lw=2.15,label='Training mean')
    b.plot(v.index,relative(v.objective),c=VIOLET,lw=1.9,ls=(0,(4,2)),label='Optimizer loss')
    best=d.held.idxmin()
    if best>=200:
        b.scatter([best],[relative(v.held).loc[best]],s=50,c=RED,edgecolors='white',lw=1,zorder=4)
    ypc(b)
    b.legend(frameon=True,facecolor='white',framealpha=.94,edgecolor='none',loc='lower left',fontsize=9.5,borderaxespad=.15)
    f.text(.04,.081,'Both sets use the same scoring mask, with brightness calibrated on separate pixels. The gray line averages adjacent training images.',color=MUTED,fontsize=10)
    f.text(.04,.040,'Thin orange lines show individual folds. The dot marks the lowest pooled held-out error. Optimizer loss uses all training pixels.',color=MUTED,fontsize=10)
    finish(f,out,'learning-curves')


def breakdown(tab,out):
    f=plt.figure(figsize=(12.4,6.1),facecolor='white')
    title(f,'Which measurements favor a longer fit?','Change in held-out prediction loss from step 200  /  Negative values mean lower error')
    a=f.add_axes([.078,.22,.391,.48]); b=f.add_axes([.567,.22,.391,.48])
    init(a,'By illumination ring',200)
    init(b,'By region on the chart',200)
    for ax in (a,b):
        ax.axhline(0,color=SLATE,lw=.95)
        ypc(ax)
    rings=pd.read_csv(tab/'rings.csv')
    for r,col in zip([1,2,4,5,6],[RED,GOLD,VIOLET,BLUE,GREEN]):
        s=rings[(rings.ring==r)&(rings['set']=='held')].set_index('step').loc[200:,'mse']
        a.plot(s.index,relative(s),c=col,lw=2,label=f'Ring {r}')
    local=pd.read_csv(tab/'regions.csv').set_index('step').loc[200:]
    for key,col,lab in [('g8',RED,'Group 8 bars'),('g9',BLUE,'Group 9 bars'),('white',VIOLET,'White reference')]:
        b.plot(local.index,relative(local[key]),c=col,lw=2.3,label=lab)
    legend_above(a,3)
    legend_above(b,3,8.9)
    f.text(.04,.075,'The ring comparison uses the full tiled query mask. Regional scores use gain and offset estimated outside every region plus a guard band.',size=10,color=MUTED)
    f.text(.04,.035,'Group 9 contains the finest bars. Curves average loss across angles of a single chart.',size=10,color=MUTED)
    finish(f,out,'regions')


def controls(tab,out):
    d=pd.read_csv(tab/'controls_curve.csv').set_index('step')
    v=pd.read_csv(tab/'curves.csv').set_index('step')
    f=plt.figure(figsize=(12.4,5.9),facecolor='white')
    title(f,'Calibration and error weighting affect the stopping point','Held-out images  /  Same reconstructions and LEDs  /  Per-LED background model')
    a=f.add_axes([.08,.22,.392,.48]); b=f.add_axes([.568,.22,.388,.48])
    init(a,'Calibration on a new view  ·  MSE × 1,000',200)
    init(b,'Change since step 200',200)
    for key,col,label in [('median',VIOLET,'Median parameters'),('angular',GOLD,'Adjacent parameters'),('mse',RED,'Calibrated on support'),('calibrated_interpolation',SLATE,'Neighbor images + calibration')]:
        y=d.loc[200:,key]
        a.plot(y.index,y*1000,color=col,lw=2.25,label=label,ls='--' if key=='calibrated_interpolation' else '-')
    b.axhline(0,c=SLATE,lw=.9)
    for key,col,label in [('held',RED,'Mean error'),('held_relative',BLUE,'Mean error relative to flat')]:
        vals=relative(v.loc[200:,key])
        b.plot(vals.index,vals,c=col,lw=2.25,label=label)
        b.scatter([vals.idxmin()],[vals.min()],s=48,c=col,edgecolors='white',zorder=4)
    ypc(b)
    legend_above(a,2)
    legend_above(b,2)
    f.text(.04,.078,'The first two curves on the left predict gain and background from training parameters alone. The other two use a separate calibration region.',color=MUTED,size=10)
    f.text(.04,.037,'Relative error divides each LED’s loss by the loss of a constant prediction before averaging. Dots show the minimum on the displayed interval.',color=MUTED,size=10)
    finish(f,out,'controls')

def choice(tab,out):
    tr=pd.read_csv(tab/'transfer.csv')
    rep=pd.read_csv(tab/'partitions.csv').groupby('trial').mean()
    deltas=100*(rep.scored/rep.fixed200-1)
    pct=pd.read_csv(tab/'choice_comparison.csv').iloc[0].percent_change
    f=plt.figure(figsize=(12.4,6.1),facecolor='white')
    title(f,'Does the validation choice improve on 200 updates?','Test loss on the other half of the withheld LEDs  /  Negative values favor validation  /  Comparisons reuse the same acquisition')
    a=f.add_axes([.073,.244,.352,.515]); b=f.add_axes([.59,.244,.365,.515])
    a.set_title('Sensitivity to the validation split',loc='left',pad=15)
    a.set_axisbelow(True)
    a.grid(axis='y',lw=.7,c=GRID)
    width=(max(deltas.max(),pct,0)-min(deltas.min(),pct,0))/35
    edges=width*np.arange(np.floor(min(deltas.min(),pct,0)/width),np.ceil(max(deltas.max(),pct,0)/width)+1)
    freq,edges,patches=a.hist(deltas,bins=edges,color='#a6b7c7',edgecolor='white',lw=.7)
    for patch in patches:
        if patch.get_x()+.5*patch.get_width()<0:patch.set_facecolor('#68a8b5')
    a.axvline(0,c=NAVY,lw=1.2,ls='--')
    a.axvline(pct,c=RED,lw=2.2,label=f'Planned split  {pct:+.2f}%')
    a.xaxis.set_major_formatter(FuncFormatter(lambda y,_: f'{y:.1f}%'))
    a.xaxis.set_major_locator(MaxNLocator(nbins=6))
    a.set_ylim(0,1.29*max(freq))
    a.tick_params(labelsize=10)
    a.legend(frameon=False,fontsize=10,loc='upper right')
    a.set_xlabel('Change in mean test loss',labelpad=8,fontsize=10.5,color=MUTED)
    a.set_ylabel('Number of partitions',labelpad=7,fontsize=10.5,color=MUTED)
    b.set_title('Choice and evaluation under different calibrations',loc='left',pad=15,fontsize=11.5)
    order=['support','angular','median']
    M=tr.pivot(index='criterion',columns='evaluation',values='percent_vs_200').loc[order,order].values
    for i in range(3):
        for j in range(3):
            v=M[i,j]
            color=mpl.colors.to_rgb(BLUE if v<0 else RED)
            saturation=.075+.62*(abs(v)/np.abs(M).max())**.75
            bg=np.array(color)*saturation+1-saturation
            b.add_patch(plt.Rectangle((j-.5,i-.5),1,1,facecolor=bg,edgecolor='white',lw=3))
            b.text(j,i,f'{v:+.2f}%',fontsize=13,weight='bold',ha='center',va='center')
    b.set(xlim=(-.5,2.5),ylim=(2.5,-.5))
    labels=['Support','Adjacent','Median']
    b.set_xticks(range(3),labels);b.set_yticks(range(3),labels)
    b.tick_params(labelsize=10,pad=6)
    b.set_xlabel('Calibration when scoring',fontsize=10.5,color=MUTED,labelpad=8)
    b.set_ylabel('Calibration when choosing',fontsize=10.5,color=MUTED,labelpad=7)
    b.spines['bottom'].set_visible(False)
    f.text(.04,.079,'Each of 2,048 replays preserves the validation counts by ring. The matrix uses the planned split, with each half taking a turn as validation.',color=MUTED,size=10)
    f.text(.04,.038,'Support fits gain and offset on separate pixels of each new view. Adjacent averages the two nearest fitted parameter pairs. Median uses the ring median.',color=MUTED,size=9.65)
    finish(f,out,'selection')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tables',type=Path,default=HERE/'tables')
    p.add_argument('--out',type=Path,default=HERE)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    learning(args.tables,args.out)
    breakdown(args.tables,args.out)
    controls(args.tables,args.out)
    choice(args.tables,args.out)
