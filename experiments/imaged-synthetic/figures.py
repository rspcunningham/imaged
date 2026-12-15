"""Generate figures from measured diagnostics and stored fields."""
from target import *
from ablate import edited
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter,FuncFormatter
from matplotlib.lines import Line2D
import argparse
INK='#132C41'; DIM='#486174'; BLUE='#236CB1'; GOLD='#C05622'; TEAL='#087F77'; LINE='#D8E2E7'; PURPLE='#7155AA'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.edgecolor':LINE,
   'axes.labelcolor':DIM,'ytick.color':DIM,'xtick.color':DIM,'text.color':INK,
   'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
   'xtick.major.size':0,'ytick.major.size':0,'xtick.major.pad':7,'ytick.major.pad':6,
   'legend.frameon':False,'svg.fonttype':'none','axes.titleweight':'bold'})
def frame(ax,title):
    ax.set_title(title,loc='left',pad=13,fontsize=12)
    ax.grid(axis='y',lw=.7,color=LINE,zorder=0)
    ax.set_axisbelow(True)
def save(fig,name):
    for ext in ['png','svg']:fig.savefig(HERE/(name+'.'+ext),dpi=185,facecolor='white')
    plt.close(fig)
def heading(fig,title,sub):
    fig.text(.049,.935,title,fontsize=20,weight='bold')
    fig.text(.05,.888,sub,fontsize=11,color=DIM)
def field(arm,n):
    if arm=='truth':
        a,p,m=build()
        return a*np.exp(1j*p)
    return np.load(HERE/'fits'/arm/f'{n:04}.npz')['object']
def white(z):
    x,y,b,c=WHITE_PATCH
    return np.mean(abs(z[y:c,x:b])**2)
def table(name):return pd.read_csv(HERE/'tables'/(name+'.csv'))
def result():
    fig=plt.figure(figsize=(12,8.25))
    heading(fig,'A false rim can improve held-out predictions',
        'Noiseless simulation   /   Only object amplitude was fitted   /   Phase, pupil and LED calibration were exact')
    c=table('compensation').query("arm=='A' and step==1000 and calibration=='true'").iloc[0]
    z=field('A',1000)
    q=edited(z,1.)
    gt=field('truth',0)
    imgs=[gt,gt+(z-q),z,q]
    vals=[0,c.added_to_truth,c.with_rim,c.removed]
    labels=['True object','Truth + false rim','Fitted object','Fit − false rim']
    colors=[INK,GOLD,BLUE,GOLD]
    for j,(f,l,v,col) in enumerate(zip(imgs,labels,vals,colors)):
        left=.049+j*.233
        ax=fig.add_axes([left,.583,.203,.234])
        ax.imshow(abs(f[15:133,13:131])**2/WHITE**2,vmin=0,vmax=1.65,cmap='gray',interpolation='nearest')
        ax.set_axis_off()
        cx=left+.1015
        fig.text(cx,.833,l,ha='center',weight='bold',fontsize=12,color=col)
        fig.text(cx,.542,f'{v*1e6:.2f}' if v else '0.00',ha='center',weight='bold',fontsize=15,color=col)
    fig.text(.5,.503,'Held-out edge MSE  ×  10⁶     ·     32 LEDs, 12 edges, 1,000 updates     ·     lower is better',
        ha='center',color=DIM,fontsize=10)
    fig.add_artist(Line2D([.05,.95],[.47,.47],lw=.8,color=LINE,transform=fig.transFigure))
    ax=fig.add_axes([.08,.133,.377,.247])
    frame(ax,'Mean edge profile at 1,000 updates')
    p=table('profiles').query("kind=='plain'")
    for a,l,col in [('truth','Truth',INK),('hard','Aperture union',TEAL),('A','Fit',BLUE)]:
        v=p[(p.arm==a)&p.step.isin([-1,1000])]
        ax.plot(v.delta+.5,v.intensity,color=col,label=l,lw=2.3,drawstyle='steps-mid' if a=='truth' else 'default')
    ax.set_xlim(-8,24);ax.set_ylim(-.03,1.67)
    ax.set_xticks([-8,0,8,16,24]);ax.set_yticks([0,.5,1,1.5],['0','0.5','White','1.5'])
    ax.set_xlabel('Distance from edge (object pixels)',labelpad=7)
    ax.legend(ncol=3,loc='lower right',handlelength=1.4,columnspacing=1.,fontsize=9)
    ax=fig.add_axes([.565,.133,.375,.247])
    frame(ax,'How much does the fit rely on the rim?')
    d=table('edits').query("arm=='A' and part=='test'")
    for s,col in [(200,DIM),(1000,BLUE)]:
        v=d[d.step==s]
        ax.plot(100*v.dose,v.local_true*1e6,label=f'{s:,} updates',lw=2.4,marker='o',markersize=5,color=col)
    ax.set_ylim(0,31);ax.set_yticks([0,10,20,30])
    ax.set_ylabel('Edge MSE  ×  10⁶',labelpad=5)
    ax.legend(ncol=1,loc='upper left',fontsize=9)
    ax.set_xticks([0,10,50,100],['0','10','50','100%'])
    ax.set_xlabel('Excess amplitude removed',labelpad=7)
    fig.text(.05,.029,'The same excess field was added to the truth and removed from the fit. All four crops share one intensity scale.',fontsize=9.8,color=DIM)
    save(fig,'rim-test')
if __name__=='__main__':result()
