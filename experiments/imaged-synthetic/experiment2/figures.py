"""Plot matched trajectories, intensity crops, and the effect on dark regions."""
from compare import P,CODES,STARTS,pd,np
from measure import WHITE
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, NullLocator
from matplotlib.colors import LinearSegmentedColormap
INK='#142D42';MUTED='#466177';LINE='#D7E1E7';ACCENT='#7353A1'
COL={'sa':'#B83D26','sg':'#DB8024','da':'#116BA4','dg':'#008477'}
STYLE={'sa':'-','da':'-','sg':(0,(5,2)),'dg':(0,(5,2))}
ORDER=['sa','sg','da','dg']
LABEL={'sa':'Sigmoid + Adam','sg':'Sigmoid + GD','da':'Direct + Adam','dg':'Direct + GD'}
HEADS=['Original start','Smooth start']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':INK,
    'axes.edgecolor':LINE,'axes.labelcolor':MUTED,'xtick.color':MUTED,'ytick.color':MUTED,
    'xtick.major.size':0,'ytick.major.size':0,'xtick.major.pad':7,'ytick.major.pad':6,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.titleweight':'bold','legend.frameon':False,'svg.fonttype':'none'})
def save(fig,name):
    for ext in ['png','svg']:
        fig.savefig(P/(name+'.'+ext),dpi=170,facecolor='white')
    plt.close(fig)
def loadtable(name):return pd.read_csv(P/'tables'/(name+'.csv'))
def header(fig,main,sub):
    fig.text(.04,.943,main,fontsize=19,weight='bold')
    fig.text(.041,.90,sub,fontsize=10.6,color=MUTED)
def legend(fig,y=.858):
    lines=[Line2D([],[],color=COL[c],ls=STYLE[c],lw=2.7,label=LABEL[c]) for c in ORDER]
    fig.legend(handles=lines,loc='center',bbox_to_anchor=(.50,y),ncol=4,handlelength=3,columnspacing=2.3,fontsize=10.5)
def format_ax(ax,title=None):
    if title:ax.set_title(title,loc='left',pad=10,fontsize=12.5)
    ax.grid(axis='y',color=LINE,lw=.7)
    ax.set_axisbelow(True)
def traces():
    return {(st,c):pd.read_csv(P/'fits'/(st+'_'+c)/'trace.csv') for st in STARTS for c in CODES}
def overall():
    t=traces()
    mt=loadtable('by_loss')
    fig,axs=plt.subplots(2,2,figsize=(12.2,9.3))
    fig.subplots_adjust(left=.086,right=.965,top=.773,bottom=.136,wspace=.16,hspace=.49)
    header(fig,'How the amplitude parameterization changes the halo',
           'Same noiseless measurements, 12 edges, 97 training LEDs. Both optimizers started from identical amplitudes within each column.')
    legend(fig,.851)
    for j,st in enumerate(STARTS):
        top,bot=axs[:,j]
        format_ax(top,HEADS[j]+'   /   equal update count')
        format_ax(bot,HEADS[j]+'   /   equal measurement error')
        for ax in [top,bot]:
            ax.set_ylim(-.09,.61)
            ax.set_yticks([0,.15,.30,.45,.60])
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            if j==0:ax.set_ylabel('Peak above white',labelpad=8)
        for code in ORDER:
            d=t[st,code];col=COL[code]
            l=dict(color=col,ls=STYLE[code],lw=2.45)
            top.plot(d.step,d.halo,**l)
            m=mt[(mt.start==st)&(mt.method==code)&(mt.mse>=1e-6)]
            bot.plot(m.mse*1e6,m.halo,**l,marker='o',ms=4)
        top.set_xlim(-5,1010);top.set_xticks([0,200,400,600,800,1000])
        top.set_xlabel('Updates',labelpad=7)
        bot.set_xscale('log');bot.set_xlim(220,.9)
        bot.set_xticks([200,100,50,20,10,5,2,1],['200','100','50','20','10','5','2','1'])
        bot.xaxis.set_minor_locator(NullLocator())
        bot.set_xlabel('Training MSE × 10⁶   (decreasing →)',labelpad=7)
    fig.text(.041,.047,'Lower panels show overshoot at the first crossing of each loss level, interpolated between consecutive updates. GD = full-batch gradient descent.',fontsize=9.65,color=MUTED)
    fig.text(.041,.021,'The smooth start removes the initial bright rim. Direct amplitude is projected to [0, 1] after each update. True overshoot is zero.',fontsize=9.65,color=MUTED)
    save(fig,'comparison')
def crops():
    t=traces()
    fig=plt.figure(figsize=(13.3,8.25))
    header(fig,'The same opaque square after 1,000 updates',
        'Each crop shows reconstructed intensity on the same scale. Numbers are mean peak overshoot across the 12 plain edges.')
    from measure import a0
    for j,c in enumerate(['ref']+ORDER):
        x=.117+.174*j
        fig.text(x+.078,.827,('Ground truth' if c=='ref' else LABEL[c]),ha='center',fontsize=11.4,
                 weight='bold',color=COL.get(c,INK))
        for i,st in enumerate(STARTS):
            y=.535-i*.35
            if j==0:fig.text(.019,y+.118,HEADS[i].replace(' ','\n'),fontsize=11.5,weight='bold',va='center')
            a=a0 if c=='ref' else np.load(P/'fits'/(st+'_'+c)/'1000.npy')
            im=(a[12:137,10:135]/WHITE)**2
            ax=fig.add_axes([x,y,.156,.253])
            plot=ax.imshow(im,vmin=0,vmax=1.7,cmap='gray',interpolation='nearest')
            ax.set_axis_off()
            val=0. if c=='ref' else t[st,c].iloc[-1].halo
            fig.text(x+.078,y-.04,f'{val:.1%}',ha='center',fontsize=12,weight='bold',color=COL.get(c,INK))
    ax=fig.add_axes([.31,.073,.46,.016])
    cb=fig.colorbar(plot,cax=ax,orientation='horizontal',ticks=[0,.5,1,1.5,1.7])
    cb.set_ticklabels(['0','0.5','White','1.5','1.7'])
    cb.outline.set_visible(False)
    fig.text(.29,.073,'Intensity',ha='right',fontsize=10)
    save(fig,'crops')
def shape():
    d=loadtable('profiles');d=d[(d.step==1000)&(d.kind=='plain')]
    z=loadtable('diagnostics')
    fig,axs=plt.subplots(2,2,figsize=(12.2,9))
    fig.subplots_adjust(left=.09,right=.965,top=.77,bottom=.135,wspace=.16,hspace=.50)
    header(fig,'Where the reconstruction error moves',
       'The edge profiles average all 12 plain edges. The opaque core is the central 39 × 39 object pixels of each 71 × 71 square.')
    legend(fig,.855)
    for j,st in enumerate(STARTS):
        top,bot=axs[:,j]
        format_ax(top,HEADS[j]+'   /   final edge profile')
        format_ax(bot,HEADS[j]+'   /   opaque core')
        top.axvspan(-.5,1.5,color='#E8E1F1',alpha=.9)
        top.step([-8,-.5,21],[0,1,1],where='post',color=INK,lw=1.4,ls=':')
        for code in ORDER:
            v=d[d.arm==st+'_'+code]
            w=z[(z.start==st)&(z.method==code)&(z.step>=20)]
            l=dict(color=COL[code],ls=STYLE[code],lw=2.15)
            top.plot(v.delta,v.intensity,**l)
            bot.plot(w.step,w.core_amplitude_rms,**l,marker='o',ms=4)
        top.set_xlim(-8,20);top.set_ylim(-.06,1.63)
        top.set_yticks([0,.5,1,1.5],['0','0.5','White','1.5'])
        top.set_xticks([-8,-4,0,4,8,12,16,20]);top.set_xlabel('Object pixels from first white row',labelpad=6)
        bot.set_yscale('log');bot.set_xlim(0,1010);bot.set_xticks([20,200,400,600,800,1000])
        bot.set_xlabel('Updates',labelpad=6)
        bot.yaxis.set_major_formatter(PercentFormatter(1,decimals=1));bot.yaxis.set_minor_locator(NullLocator())
        if j==0:
            top.set_ylabel('Relative intensity',labelpad=5)
            bot.set_ylabel('RMS amplitude / clear amplitude',labelpad=4)
    fig.text(.043,.05,'The shaded strip covers the first two nominally white rows, which drove the compensating halo in the gradient test.',color=MUTED,fontsize=10)
    fig.text(.043,.022,'The dotted line is the true step. Peaks here may be lower than the mean individual peak when their positions differ across edges.',color=MUTED,fontsize=10)
    save(fig,'profiles')
if __name__=='__main__':
    overall();shape();crops()
