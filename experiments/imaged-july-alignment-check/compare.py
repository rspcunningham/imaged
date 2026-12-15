"""Compare existing July raw-image diagnostics with geometric parallax for a parallel LED board."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import pandas as pd
import numpy as np
D=Path(__file__).resolve().parent
T=D.parent/'imaged-july-angular'/'tables'
a=pd.read_csv(T/'bf_survey.csv')
u=pd.read_csv(T/'distance.csv').query('ring==4 and n>=100')
pitch=1.12/2.7 # microns in specimen plane
k=224*pitch/.525
parallax=k*pitch/62500
rows=[]
for j,h in a.groupby('ring'):
    p=h[['x','y']].values-616
    v=h[['dx','dy']].values
    other=a[a.ring!=j]
    q=other[['x','y']].values-616
    t=other[['dx','dy']].values
    slope=np.sum((p-p.mean(0))*(v-v.mean(0)))/np.sum((p-p.mean(0))**2)
    for name,s in [('constant',0),('board',parallax),('field',slope)]:
        b=np.mean(v-s*p,axis=0)
        rows.append(dict(fit_ring=j,test_ring=3-j,model=name,shift_per_crop=s*224,
                         dx=b[0],dy=b[1],test_rmse=np.sqrt(np.mean((t-q*s-b)**2))))
res=pd.DataFrame(rows)
res.to_csv(D/'checks.csv',index=False)
print(res.round(4))
ink='#132F47';muted='#4B6375';teal='#00796F';rust='#B94721';blue='#285C97'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':muted,'ytick.color':muted,'xtick.color':muted,
     'axes.labelpad':7,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
     'axes.spines.bottom':False,'axes.axisbelow':True,'grid.color':'#dce6ed','xtick.major.size':0,'ytick.major.size':0,'xtick.major.pad':5,'ytick.major.pad':6})
f=plt.figure(figsize=(11.6,4.75))
l=f.add_axes([.075,.245,.383,.54]);r=f.add_axes([.562,.245,.396,.54])
f.text(.032,.923,'A    The apparent angle varies across the field',weight='bold',size=12)
f.text(.525,.923,'B    The light falls off gradually near the pupil',weight='bold',size=12)
for j,col,marker in [(1,blue,'o'),(2,teal,'s')]:
    h=a.query('ring==@j').groupby('x').dx.mean()
    l.plot(h.index,h.values,color=col,lw=1.6,ms=6,marker=marker,label='Ring '+str(j))
p=np.array([130,1100])
l.plot(p,-3.4464+parallax*(p-616),color=rust,ls='--',lw=2,label='LED distance alone')
l.set(xlim=(125,1120),ylim=(-12.3,5.5),xticks=h.index,yticks=[-12,-8,-4,0,4],xlabel='Horizontal position on sensor (pixels)',ylabel='Horizontal shift (Fourier bins)')
l.legend(frameon=False,loc='lower right',fontsize=9)
l.grid(axis='y')
d=u.start.values+1
r.set_yscale('log')
r.fill_between(d,100*u.p10.to_numpy(),100*u.p90.to_numpy(),color=teal,alpha=.14,lw=0)
r.plot(d,100*u['median'].values,color=teal,lw=2,marker='o',ms=4)
r.axvline(25.5,ls='--',color=muted)
r.text(26.3,80,'Approximate pupil edge',fontsize=9,color=muted)
for x,led,h in [(29.7,'15',15),(42.4,'03',6)]:
    r.annotate('LED '+led,(x,np.interp(x,d,100*u['median'])),xytext=(x+1.6,h),fontsize=10,ha='center',color=ink,arrowprops=dict(arrowstyle='-',color=ink,lw=.8))
r.set(xlim=(19.5,52),ylim=(.55,150),xticks=[21,25.5,30,35,40,45,50],yticks=[1,3,10,30,100],yticklabels=['1%','3%','10%','30%','100%'],xlabel='Distance from pupil center (Fourier bins)',ylabel='Signal relative to central LED')
r.yaxis.set_minor_locator(NullLocator())
r.grid(axis='y')
f.text(.032,.069,'A    Points average bright-field measurements by column. The dashed line uses the recorded 62.5 mm height with a shared center offset.',color=muted,size=9.25)
f.text(.032,.024,'B    Ring 4 median and 10th–90th percentiles on high-transmission tiles, corrected for exposure. The signal includes scattering and background.',color=muted,size=9.25)
f.savefig(D/'comparison.png',dpi=170)
f.savefig('/tmp/shiftcheck.png',dpi=85)
