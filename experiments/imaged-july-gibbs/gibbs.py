"""Gibbs control for the real July target, with numerical Fourier optics and measured positions."""
import numpy as np,pandas as pd
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.special import sici,expit
from scipy.ndimage import gaussian_filter1d
R=Path(__file__).resolve().parent
T=R/'tables'
I=R/'inputs'
P=896
X=np.arange(-25,36)
geom=pd.read_csv(I/'flanks.csv')
geo=geom[geom.side==1].set_index('name')
names=['Square','8.1 Y','8.6 Y']
widths=[60,64,47]
opt=pd.read_csv(I/'optics.csv')
opt=opt[opt.arm=='SN'].pivot(index=['fold','step'],columns='name',values='cycles_per_field')
data=pd.read_csv(I/'profiles.csv')
def step(x,c):
    return (.5+sici(2*np.pi*x*c/P)[0]/np.pi)**2
def profiles(frac=2,variant=False):
    # Continuous Fourier coefficients of each binary rectangle, in units of object pixels.
    # Zero reference point is the bottom boundary of the last bar.
    q=np.arange(-90*frac,90*frac+1)/frac
    f=q/P
    r=np.hypot(q[:,None],q[None,:])
    ey=np.exp(2j*np.pi*X[:,None]*f[None,:])
    ex=[np.exp(2j*np.pi*f[:,None]*(np.arange(n)-(n-1)/2)[None,:]) for n in widths]
    shapes={}
    for e,key in enumerate(names):
        for scale in ([1.] if not variant else [.94,1.,1.06]):
            for duty in ([.5] if not variant or e==0 else [.45,.5,.55]):
                if e==0:
                    w=h=88.*scale
                    centers=[-h/2.]
                else:
                    p=geo.loc[key].pitch*scale
                    h=p*duty
                    w=2.5*p
                    centers=[-h/2-j*p for j in range(3)]
                bx=w*np.sinc(w*f)/(P*frac)
                by=h*np.sinc(h*f)/(P*frac)*sum(np.exp(-2j*np.pi*f*y) for y in centers)
                shapes[e,scale,duty]=by[:,None]*bx[None,:]
    for k in range(4):
        xy=np.load(I/f'kxy{k}.npy')[:,:97].T*224
        fy,fx=np.meshgrid(q,q,indexing='ij')
        d=cKDTree(-xy).query(np.stack([fx,fy],axis=-1))[0]
        for n in [200,500,1000]:
            row=opt.loc[k,n]
            p=row['Pupil radius'];a=row['Outer support limit'];b=row['Inner support limit']
            assert np.isclose(p+np.linalg.norm(xy,axis=1).max(),a)
            masks={'Union':d<=p}
            if not variant:
                masks.update({'Disk':r<=a,'Soft':expit((p-d)/.5),'Inner':r<=b})
            for case,mask in masks.items():
                for (e,scale,duty),shape in shapes.items():
                    z=1-(ey@(shape*mask))@ex[e]
                    yield k,n,case,e,scale,duty,(abs(z)**2).mean(1)
            if not variant:yield k,n,'Step',0,1.,.5,step(X,a)
def stats(y):
    hi=25+np.argmax(y[25:39])
    lo=hi+1+np.argmin(y[hi+1:50])
    return dict(peak=y[hi]-1,dip=1-y[lo],pk=X[hi],tr=X[lo],gap=lo-hi,old_dip=1-y[37:50].min())
def run():
    rows=[];lines=[]
    def add(k,n,key,e,y):
        attrs=dict(fold=k,step=n,source=key,edge=e,name=names[e])
        assert y.shape==X.shape
        for s in [0,1.5]:
            rows.append(dict(**attrs,sigma=s,**stats(gaussian_filter1d(y,s) if s else y)))
        lines.extend([dict(**attrs,x=x,intensity=a) for x,a in zip(X,y)])
    sel=data[(data.arm=='SN')&(data.step.isin([200,500,1000]))&(data.fold>=0)]
    for (k,n,e),v in sel.groupby(['fold','step','edge']):
        if e not in [0,1,2]:continue
        add(k,n,'July',e,v.sort_values('delta').intensity.to_numpy())
    assert len(rows)==72
    for k,n,key,e,s,w,y in profiles():add(k,n,key,e,y)
    df=pd.DataFrame(rows);df.to_csv(T/'gibbs.csv',index=False)
    pd.DataFrame(lines).to_csv(T/'profiles.csv',index=False)
    d=df[df.sigma==0].groupby(['source','step'])[['peak','dip','pk','tr','gap','old_dip']].mean()
    d.to_csv(T/'summary.csv')
    print(d.round(4).to_string(),flush=True)
    print(df[(df.step==1000)&(df.sigma==0)].groupby(['source','name'])[['peak','dip','pk','tr','gap']].mean().round(4),flush=True)
    outer=opt['Outer support limit'].to_numpy()
    print('Ideal analytic isolated step',step(np.array([.5,1]),P),P/(2*outer).mean(),flush=True)
    alt=[dict(fold=k,step=n,edge=e,scale=s,duty=w,**stats(y)) for k,n,key,e,s,w,y in profiles(2,True)]
    a=pd.DataFrame(alt);a.to_csv(T/'sensitivity.csv',index=False)
    print('Sensitivity',a.groupby(['step','scale','duty']).peak.mean().round(3).to_string(),flush=True)
    large=[dict(fold=k,step=n,edge=e,source=key,**stats(y)) for k,n,key,e,s,w,y in profiles(3)]
    b=pd.DataFrame(large);b.to_csv(T/'larger_box.csv',index=False)
    print('3x size',b[b.source=='Union'].groupby('step').peak.mean())
if __name__=='__main__':run()
