"""Figures and paired checks for Experiment 1. No model fitting."""
from pathlib import Path
import sys, json
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm
ROOT=Path(__file__).resolve().parent
HERE=ROOT.parent
sys.path.insert(0,str(HERE))
from target import build,WHITE,WHITE_PATCH
def read(k):return pd.read_csv(ROOT/'tables'/(k+'.csv'))
INK='#142C43';DIM='#465F76';GRID='#DFE6EC';O='#BE501D';T='#007F76';V='#6344A9';B='#2867B4';G='#879CAF'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':INK,
'axes.labelcolor':DIM,'axes.edgecolor':GRID,'xtick.color':DIM,'ytick.color':DIM,
'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
'xtick.major.size':0,'ytick.major.size':0,'xtick.major.pad':6,'ytick.major.pad':5,
'axes.titleweight':'bold','legend.frameon':False,'svg.fonttype':'none'})
def save(fig,name):
    for ext in ('png','svg'):
        fig.savefig(ROOT/(name+'.'+ext),dpi=175,facecolor='white')
    plt.close(fig)
def title(fig,t,s):
    fig.text(.052,.935,t,weight='bold',fontsize=19)
    fig.text(.053,.89,s,fontsize=10.8,color=DIM)
def style(a,t):
    a.set_title(t,loc='left',fontsize=12,pad=14)
    a.grid(axis='y',color=GRID,lw=.7)
    a.set_axisbelow(True)
def gradfig():
    fig,axs=plt.subplots(3,3,figsize=(14,10.5))
    fig.subplots_adjust(left=.085,right=.975,bottom=.116,top=.80,wspace=.20,hspace=.32)
    title(fig,'Which way does the loss push the edge?',
          'Each curve averages 12 edges. Positive values favor more amplitude. All columns use the same distance scale.')
    prof=read('profiles')
    cases=[('A','Original fit',INK),('B','Black corrected',O),('C','Only black errors',B),('D','Exact truth',G)]
    rings=['0','1','2','4','5','6']
    cols=['#477773','#1B8464','#1185B7','#CC7C23','#C64C39','#8047AC']
    for i,step in enumerate((50,200,1000)):
        d=prof[prof.step==step]
        for j,ax in enumerate(axs[i]):
            ax.axvspan(-12,-.5,color='#F1F4F6',zorder=-3)
            ax.axvline(-.5,color=G,lw=.9,ls=':')
            ax.axhline(0,lw=.85,color=G)
            ax.set_xlim(-11,23)
            ax.set_xticks([-10,-5,0,5,10,15,20])
            ax.grid(axis='y',color=GRID,lw=.6)
            ax.set_axisbelow(True)
            if j==0:
                for lab,text,color in cases:
                    q=d[(d.ring=='all')&(d.case==lab)]
                    ax.plot(q.delta,q.descent*1e9,color=color,lw=2,label=text,ls='--' if lab=='D' else '-')
                ax.set_ylabel(f'{step:,} updates\n−∂L/∂a  ×  10⁹',weight='bold',labelpad=9)
                ax.set_ylim(-32,23)
            else:
                tag='B' if j==1 else 'C'
                for ring,col in zip(rings,cols):
                    q=d[(d.ring==ring)&(d.case==tag)]
                    ax.plot(q.delta,q.descent*1e9,label='Ring '+ring,color=col,lw=1.9)
                ax.set_ylim(-14,11)
            if i==0:ax.set_title(['All 97 training LEDs','Black corrected, by ring','Only black errors, by ring'][j],loc='left',pad=12)
            if i==2:ax.set_xlabel('Object pixels from first white pixel',labelpad=6)
    fig.legend(*axs[0,0].get_legend_handles_labels(),bbox_to_anchor=(.045,.872),loc='upper left',fontsize=9.3,ncol=4,columnspacing=1.1,handlelength=1.5)
    fig.legend(*axs[0,1].get_legend_handles_labels(),bbox_to_anchor=(.515,.872),loc='upper left',fontsize=9.3,ncol=6,columnspacing=1.1,handlelength=1.4)
    fig.text(.052,.033,'Gray shading marks the opaque side. Ring contributions use the full loss denominator and sum to the corresponding curve on the left.',color=DIM,fontsize=10)
    save(fig,'gradients')
def compare():
    a,p,m=build()
    coords=[];u=np.arange(-14,32)
    for box in m['squares']:
        if box['kind']!='plain':continue
        for c,s in [(1,0),(0,1),(-1,0),(0,-1)]:
            v=np.arange(-22,23)[None,:];d=u[:,None]+36
            coords.append((box['cy']+s*d+c*v,box['cx']+c*d-s*v))
    y,x=np.moveaxis(np.array(coords),1,0)
    rows=[];profiles=[];allcurves=[]
    for step in (0,50,200,1000):
        for label,img in [('baseline',abs(np.load(HERE/'fits'/'A'/f'{step:04d}.npz')['object'])),('clamp',np.load(ROOT/'clamped'/f'{step:04d}.npy'))]:
            ii=img.astype(float)**2
            x0,y0,x1,y1=WHITE_PATCH
            w=ii[y0:y1,x0:x1].mean()
            z=ii[y,x].mean(axis=2)
            for i,v in enumerate(z):
                peak=v[(u>=0)&(u<14)].max()
                j=np.where((u>=0)&(u<14))[0][v[(u>=0)&(u<14)].argmax()]
                orientation=i%4
                pos=(x if orientation%2==0 else y)[i,j,22]
                phase=(pos if orientation<2 else -pos-1)%4
                for k,val in zip(u,v):allcurves.append(dict(step=step,arm=label,edge=i,delta=k,intensity=val/WHITE**2))
                rows.append(dict(step=step,arm=label,edge=i,peak_row=u[j],outward_grid_phase=phase,peak=peak/w-1,peak_true=peak/WHITE**2-1,
                                 first_white=v[u==0][0]/WHITE**2,second_white=v[u==1][0]/WHITE**2,
                                 mean_inner_two=v[(u==-2)|(u==-1)].mean()/WHITE**2))
            for k,q in zip(u,z.mean(0)/WHITE**2):
                profiles.append(dict(step=step,arm=label,delta=k,intensity=q))
    df=pd.DataFrame(rows)
    df.to_csv(ROOT/'tables'/'intervention_edges.csv',index=False)
    print(df.groupby(['step','arm']).mean().round(5))
    prof=pd.DataFrame(profiles)
    prof.to_csv(ROOT/'tables'/'intervention_profiles.csv',index=False)
    pd.DataFrame(allcurves).to_csv(ROOT/'tables'/'individual_profiles.csv',index=False)
    return prof
def mainfig(prof):
    fig=plt.figure(figsize=(12.8,8.35))
    title(fig,'Fixing the dark pixels early reduces the halo',
        'Amplitude-only reconstruction   /   Noiseless data   /   97 LEDs   /   Phase, pupil, gains and backgrounds fixed at truth')
    ax=fig.add_axes([.081,.565,.376,.238]);style(ax,'Peak above white, averaged over 12 edges')
    d=read('clamped')
    for k,label,color in [('base_overshoot','Original fit',O),('overshoot','Black fixed from start',T)]:
        ax.plot(d.step,d[k]*100,color=color,label=label,lw=2.6)
        v=d[k].iloc[-1]*100
        ax.scatter([1000],[v],color=color,s=25,zorder=3)
        ax.text(1018,v,f'{v:.1f}%',color=color,weight='bold',va='center')
    ax.set_ylim(0,61);ax.set_yticks([0,20,40,60]);ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_xlim(-8,1180);ax.set_xticks([0,200,400,600,800,1000])
    ax.set_xlabel('Optimizer updates',labelpad=6)
    ax.legend(loc='lower right',ncol=2,handlelength=1.5,fontsize=9.5,columnspacing=1.4)
    ax=fig.add_axes([.563,.565,.387,.238]);style(ax,'Individual edges and mean at 1,000 updates')
    ax.axvspan(-.5,1.5,color='#E9E4F7')
    ax.step([-6,-.5,19],[0,1,1],where='post',color=INK,lw=1.6,ls='--',label='Truth')
    each=read('individual_profiles').query('step==1000')
    for label,col in [('baseline',O),('clamp',T)]:
        for _,c in each[each.arm==label].groupby('edge'):
            ax.plot(c.delta,c.intensity,color=col,lw=.78,alpha=.17,zorder=1)
        s=prof[(prof.arm==label)&(prof.step==1000)]
        ax.plot(s.delta,s.intensity,color=col,lw=2.6)
    ax.set_xlim(-5,18);ax.set_ylim(-.03,1.68)
    ax.set_xticks([-4,0,4,8,12,16]);ax.set_yticks([0,.5,1,1.5],['0','0.5','White','1.5'])
    ax.set_xlabel('Object pixels from first white pixel',labelpad=6)
    ax.legend(loc='upper right',fontsize=9.5)
    ax.annotate('First two white pixels',xy=(.5,.23),xytext=(5,.24),fontsize=9.5,color=V,arrowprops=dict(arrowstyle='->',color=V))
    fig.add_artist(Line2D([.053,.95],[.46,.46],lw=.8,color=GRID,transform=fig.transFigure))
    fig.text(.053,.405,'What happens if we change pixels after the fit?',fontsize=14,weight='bold')
    fig.text(.053,.365,'Each test starts from the 1,000-update reconstruction. The original peak pixels stay untouched.',fontsize=10.5,color=DIM)
    ax=fig.add_axes([.318,.131,.626,.182])
    tests=read('localization').query('step==1000').set_index('case')
    names=['A','B','correct_01','correct_dark_01']
    labels=['Leave the fit alone','Correct black pixels','Correct first two white pixels','Correct both regions']
    ax.axvline(0,c=INK,lw=1)
    for i,k in enumerate(names):
        v=tests.loc[k,'peak_descent']*1e9
        col=INK if k=='A' else (O if v>0 else B)
        ax.barh(3-i,v,height=.5,color=col)
        ax.plot(v,3-i,'o',color=col,ms=4)
        ax.text(v+(.48 if v>=0 else -.48),3-i,f'{v:+.2f}',ha='left' if v>=0 else 'right',va='center',weight='bold',color=col)
    ax.set_yticks([3,2,1,0],labels);ax.set_xlim(-23.5,8);ax.set_xticks([]);ax.spines['bottom'].set_visible(False)
    ax.text(-15,-.93,'←  Pushes the rim darker',ha='center',color=B,weight='bold')
    ax.text(3.65,-.93,'Pushes it brighter  →',ha='center',color=O,weight='bold')
    fig.text(.053,.026,'Bars show the mean negative loss gradient at the original peak of each of 12 edges (× 10⁹). The gradient is measured before the sigmoid and Adam.',fontsize=9.5,color=DIM)
    save(fig,'cause')
if __name__=='__main__':
    gradfig()
    if (ROOT/'clamped'/'1000.npy').exists():mainfig(compare())
