"""Summarize original July checkpoints. All ratios normalize to the contemporaneous bright-field gain."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
D=Path(__file__).resolve().parent
T=D.parent/'imaged-july-radiometry'/'tables'
p=pd.read_csv(T/'gains.csv').query('arm=="SN"').copy()
assert 3 not in set(p.ring)
for _,f in p.groupby(['fold','step']):
    bf=f[f.ring<3]
    assert len(bf)==16 and len(f)==97
    np.testing.assert_allclose(f.gain/np.exp(np.mean(np.log(bf.gain))),f.relative,rtol=1e-5)
p=p[p.ring>3]
s=pd.read_csv(T/'object.csv').query('arm=="SN"').copy()
cut=pd.read_csv(D.parent/'imaged-july-gibbs'/'tables'/'summary.csv').query('source=="Union"')
led=p.pivot(index=['ring','filename','fold'],columns='step',values='relative')
assert len(led)==4*81 and led.notna().all().all()
led['late_ratio']=led[1000]/led[200]
led.to_csv(D/'per_split.csv')
u=led.groupby(['ring','filename']).late_ratio.agg(['median','min','max','size']).reset_index()
assert u['size'].eq(3).all()
u['led']=u.filename.str[7:9].astype(int)
u['angle']=360*u.led/u.ring.map({4:24,5:36,6:48})
u.to_csv(D/'led.csv',index=False)
summary=s.groupby('step')[['halo','loss','band_rms','gm4','gm5','gm6']].mean()
summary['ideal']=cut.set_index('step').peak
op=[]
for (k,n,r),f in p.groupby(['fold','step','ring']):
    half={4:12,5:18,6:24}[r]
    g=f.set_index(f.filename.str[7:9].astype(int)).relative
    for j in range(half):
        if j in g and j+half in g:
            op.append(dict(fold=k,step=n,ring=r,first=j,second=j+half,gainA=g[j],gainB=g[j+half],
                           log_ratio=np.log(g[j]/g[j+half])))
pairs=pd.DataFrame(op)
pairs.to_csv(D/'pairs.csv',index=False)
for r,f in pairs.groupby('ring'):
    summary[f'opposite_ratio_{r}']=np.exp(f.log_ratio.abs().groupby(f.step).mean())
summary.to_csv(D/'summary.csv')
print(summary.round(4).to_string())
print(u.groupby('ring')['median'].agg(['min','median','max']))
red='#b74429';teal='#007c70';blue='#235f9f';ink='#132f48';gray='#516a7c'
plt.rcParams.update({'text.color':ink,'font.size':10.25,'axes.labelcolor':gray,'axes.labelpad':7,'xtick.color':gray,'ytick.color':gray,'axes.spines.left':False,'axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.right':False,'xtick.major.size':0,'ytick.major.size':0,'xtick.major.pad':6,'ytick.major.pad':6,'axes.axisbelow':True,'grid.color':'#dce6eb'})
f=plt.figure(figsize=(11.2,4.6))
l=f.add_axes([.079,.257,.37,.529]);a=f.add_axes([.56,.257,.404,.529])
f.text(.033,.911,'A    Edge intensity above white',size=12.7,weight='bold')
f.text(.518,.911,'B    Change in gain by LED direction',size=12.7,weight='bold')
for _,v in s.groupby('fold'):l.plot(v.step,v.halo,color=red,alpha=.23,lw=1.3)
l.plot(summary.index,summary.halo,color=red,lw=2.6,marker='o',label='July reconstruction')
l.plot(summary.index,summary.ideal,color=teal,lw=2.5,marker='o',label='Ideal aperture cutoff')
l.set(ylim=(0,.9),xticks=[200,500,1000],xticklabels=['200','500','1,000'],xlabel='Optimizer updates',yticks=[0,.2,.4,.6,.8])
l.yaxis.set_major_formatter(PercentFormatter(1,decimals=0));l.grid(axis='y')
l.text(191,.749,'July reconstruction',weight='bold',color=red)
l.text(191,.055,'Ideal aperture cutoff',weight='bold',color=teal)
for y,c in [(4,gray),(5,teal),(6,blue)]:
    v=u[u.ring==y]
    a.scatter(v.angle,v['median']-1,s=27,edgecolors='white',linewidths=.45,color=c,label=f'Ring {y}')
a.set(ylim=(-.9,.51),xlim=(-9,367),xticks=[0,90,180,270,360],xticklabels=['0°','90°','180°','270°','360°'],yticks=[-.8,-.6,-.4,-.2,0,.2,.4],xlabel='Angle around the ring from LED 00')
a.yaxis.set_major_formatter(PercentFormatter(1,decimals=0));a.grid(axis='y')
a.axhline(0,c=gray,ls='--',lw=1.15)
a.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,1.19),columnspacing=1.5,handletextpad=.2,fontsize=9.7)
f.text(.033,.092,'Left   Thin lines show the four July splits. The ideal curve uses the fitted aperture and ideal chart coefficients.',size=9.6,color=gray)
f.text(.033,.044,'Right   Each dot shows one LED’s median change from 200 to 1,000 updates across its three training splits, relative to bright-field.',size=9.6,color=gray)
f.savefig(D/'drift.png',dpi=170)
f.savefig('/tmp/scalecheck.png',dpi=86)
