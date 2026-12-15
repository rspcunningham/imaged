"""Visualize synthetic fields and scores computed by the experiment."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
D=Path(__file__).resolve().parent
S=D.parent/'imaged-synthetic'
ink='#123049'; grey='#4a6376'; red='#b64323'; blue='#2d61a1'; green='#007e6d'; grid='#dce5ea'; violet='#765496'
plt.rcParams.update({'font.size':10.5,'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':grey,'xtick.color':grey,'ytick.color':grey,'xtick.major.size':0,'ytick.major.size':0,'axes.spines.left':False,'axes.spines.right':False,'axes.spines.bottom':False,'axes.spines.top':False,'axes.axisbelow':True,'grid.color':grid,'grid.linewidth':.7,'axes.labelpad':6})
def save(f,n):
    f.savefig(D/(n+'.png'),dpi=180)
    f.savefig('/tmp/inverse-'+n+'.png',dpi=82)
    plt.close(f)
def plot_invisible():
    f=plt.figure(figsize=(11.6,5.25))
    f.text(.038,.908,'How much of a detail reaches the camera?',weight='bold',size=17.5)
    f.text(.038,.835,'Equal-strength patterns added to a blank patch of the original object. All 129 simulated camera images were compared.',color=grey)
    for i,p in enumerate([16,4]):
        u=.038+i*.214
        z=np.load(D/f'period{p}.npy')
        a=f.add_axes([u,.258,.194,.446])
        a.imshow((z[163:223,255:315]/.55)**2,cmap='gray',vmin=.71,vmax=1.29,interpolation='nearest')
        a.axis('off')
        f.text(u+.097,.738,f'{p} pixels per cycle',ha='center',weight='bold',color=[blue,red][i],size=11.4)
        f.text(u+.097,.193,['Clear response','Near numerical noise'][i],ha='center',color=[blue,red][i],size=10.4)
    a=f.add_axes([.56,.268,.383,.398])
    q=pd.read_csv(D/'sensitivity.csv').sort_values('period')
    a.loglog(q.period,q.raw_rms,'o-',lw=1.7,c=grey,ms=4.6)
    a.set_xticks([2,4,6,9,16,32],['2','4','6','9','16','32'])
    a.tick_params(which='minor',bottom=False,left=False)
    a.grid(axis='y');a.set_xlabel('Object pixels per cycle')
    f.text(.56,.738,'Change in the simulated measurements',size=11.1,weight='bold')
    for p,c in [(4,red),(16,blue)]:a.scatter(p,q[q.period.eq(p)].raw_rms,s=68,c=c,zorder=5)
    f.text(.038,.064,'The plot uses a logarithmic scale. Each step upward is a tenfold increase in the root mean square change in camera intensity.',color=grey,size=9.7)
    save(f,'sensitivity')
if __name__=='__main__':plot_invisible()
def report():
    z=pd.read_csv(D/'evaluation.csv').set_index('name')
    view=[('Truth','truth',np.load(S/'truth.npz')['amplitude'],ink),('Original fit','original_1000',abs(np.load(S/'fits/A/1000.npz')['object']),red),
          ('Network alone','cnn',np.load(D/'learned.npy'),violet),
          ('Smooth start + GD','smooth_dg_1000',np.load(S/'experiment2/fits/smooth_dg/1000.npy'),blue),
          ('Network + GD','cnn_dg_1000',np.load(D/'dg_1000.npy'),green)]
    f=plt.figure(figsize=(13.2,7.55))
    f.text(.032,.935,'Can a learned inverse recover the original image?',size=18,weight='bold')
    f.text(.032,.884,'One unseen, noiseless chart    /    97 camera views    /    All iterative fits get 1,000 updates and the true phase    /    GD means gradient descent',size=10.6,color=grey)
    for i,lbl in enumerate(['Plain edge','Real bright rim','Fine bars']):
        y=.687-.172*i
        f.text(.03,y,lbl,size=10.8,color=ink,weight='bold')
        f.text(.03,y-.03,['No halo','18% peak','Two directions'][i],size=9,color=grey)
    for j,txt in enumerate(['False halo','Image error','Fine-bar error']):
        f.text(.03,.221-j*.046,txt,size=10.4,color=grey)
    for i,(title,key,amp,color) in enumerate(view):
        x=.146+.168*i
        f.text(x+.078,.811,title,size=11.6,weight='bold',ha='center',color=color)
        img=(amp/.55)**2
        for j,crop in enumerate([img[43:107,18:126],img[43:107,157:265],np.concatenate([img[316:366,465:519],img[445:495,465:519]],axis=1)]):
            a=f.add_axes([x,.638-.172*j,.156,.158])
            a.imshow(crop,cmap='gray',vmin=0,vmax=1.70,interpolation='nearest',aspect='equal')
            a.axis('off')
        for j,m in enumerate(['halo','field_rmse','bar_intensity_rmse']):
            v=z.loc[key,m]
            s=f'{v:.1%}' if j==0 else f'{v:.3f}'
            f.text(x+.078,.221-j*.046,s,ha='center',color=color,size=11.6,weight='bold')
    f.text(.03,.057,'Lower is better for all three scores. Image error measures field amplitude. Fine-bar error measures intensity relative to true white in six small patterns.',size=9.9,color=grey)
    save(f,'comparison')
if __name__=='__main__' and (D/'dg_1000.npy').exists() and 'cnn_dg_1000' in set(pd.read_csv(D/'evaluation.csv').name):report()
