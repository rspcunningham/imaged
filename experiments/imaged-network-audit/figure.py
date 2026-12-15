from pathlib import Path
import numpy as np,pandas as pd, matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import sys
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D.parent/'imaged-july-factorial'),str(D.parent/'imaged-july-whole')]
from metrics import LAYOUTS,profile
from plot import crop,white
T=pd.read_csv(D/'modulation.csv')
A=pd.read_csv(D/'paired_probe.csv')
assert len(A)==32 and (A['corr']>A.wrong_corr).all() and abs(A['corr']-A.unmodified_corr).max()<1.e-5
assert len(T)==2*7*18
co={'original':'#ba4d25','network':'#22639e','network_gd':'#007563'}
labels={'original':'Original solver','network':'Network alone','network_gd':'Network + GD'}
ink='#183348';muted='#465f72'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10.3,'text.color':ink,'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted,'axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.left':False,'axes.spines.right':False,'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True})
fig=plt.figure(figsize=(12.1,5.5))
fig.text(.046,.92,'July chart   /   Stripe strength and position',weight='bold',size=18)
fig.text(.046,.851,'Full field   •   1,000 updates for both fits   •   Unclipped intensity relative to the same clear patch',color=muted,size=11)
ax=fig.add_axes([.07,.24,.382,.47]);bx=fig.add_axes([.56,.24,.393,.47])
for g in [ax,bx]:g.grid(axis='y',color='#dce6ec')
ax.set_title('Strength at each bar spacing',fontweight='bold',pad=12,fontsize=12.2)
bx.set_title('Across the finest vertical bars',fontweight='bold',pad=12,fontsize=12.2)
for i in [-1,0,1]:bx.axvspan(i-.25,i+.25,color='#dde5ea',lw=0,zorder=-2)
for method in co:
    table=T[(T.method==method)&(T.placement=='bf')&(T.updates.isin([0,1000]))].groupby('element').magnitude.mean()
    ax.plot([str(v) for v in table.index],table.values,'o-',color=co[method],label=labels[method],lw=2.2,ms=5)
    J=D.parent/'imaged-july-whole'
    obj=np.load(J/'network.npy') if method=='network' else np.load(J/method/'1000.npz')['object']
    im=abs(obj.astype(complex))**2
    im/=crop(im,white).mean()
    b=next(k for k in LAYOUTS['bf'].itertuples() if k.name=='9.3 X')
    u,y,_=profile(im,b._replace(x=b.x+16,y=b.y+688))
    bx.plot(u,y,color=co[method],lw=2.2)
ax.set(ylim=(0,2.52),xlabel='USAF element',ylabel='Fundamental amplitude / white')
bx.set(ylim=(0,5.15),xlim=(-1.25,1.25),xticks=[-1,-.5,0,.5,1],xlabel='Distance from middle bar in periods',ylabel='Intensity / white')
fig.legend(*ax.get_legend_handles_labels(),ncol=3,frameon=False,loc='upper right',bbox_to_anchor=(.965,.995),fontsize=10.5)
fig.text(.046,.08,'Left shows the mean of both orientations, regardless of stripe position. Gray bands at right mark dark bars under the bright-field registration.',color=muted,fontsize=9.8)
fig.text(.046,.035,'The alternate registration shifts these bars by about 0.24 periods. The precise placement is uncertain. Neither graph is a calibrated MTF.',color=muted,fontsize=9.8)
fig.savefig(D.parent/'July-stripe-strength.png',dpi=100)
plt.close(fig)
fig=plt.figure(figsize=(11.8,5.25))
fig.text(.037,.907,'Does the frozen network use the outer views?',weight='bold',size=18)
fig.text(.037,.838,'32 new synthetic pairs   •   Identical inner views   •   Fine texture near the spacing of group 9.3   •   No retraining',color=muted,size=11)
z=np.load(D/'probe_example.npz')
for x,image,title in zip([.038,.273],['perturbation','change'],['Injected texture','Network response']):
    ax=fig.add_axes([x,.247,.22,.484])
    ax.imshow(z[image][144:-144,144:-144],cmap='gray',vmin=-.12,vmax=.12,interpolation='hanning')
    ax.axis('off');ax.set_title(title,fontweight='bold',size=12,pad=12)
bx=fig.add_axes([.566,.247,.393,.484])
bx.set_title('Correlation for each scene pair',fontweight='bold',size=12,pad=12)
bx.grid(axis='y',color='#dce6ec');bx.axhline(0,color=muted,lw=.9)
for i in range(len(A)):bx.plot([i+1,i+1],[A.wrong_corr[i],A['corr'][i]],color='#cdd9de',lw=1.7)
for c,k,title in [('#007563','corr','Correct texture'),('#885c93','wrong_corr','Unrelated texture')]:
    bx.scatter(range(1,33),A[k],s=24,c=c,label=title,zorder=4)
bx.set(xlim=(0,33),xticks=[1,8,16,24,32],yticks=[-.1,0,.1,.2,.3,.4],ylim=(-.11,.51))
bx.legend(ncol=2,loc='upper left',frameon=False,fontsize=9.4)
fig.text(.037,.128,'The first pair is shown at left. Both panels show half the difference in object amplitude on the same scale. Gray means no change.',color=muted,fontsize=10)
fig.text(.037,.073,'The mean correlation was 0.261 with the correct pattern and 0.006 with an unrelated one. The average response along the true pattern was 16%.',color=ink,fontsize=10)
fig.savefig(D.parent/'Outer-view-test.png',dpi=100)
