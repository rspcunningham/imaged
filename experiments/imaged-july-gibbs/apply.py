"""Real field vs zero-phase target model under the identical discrete support mask."""
from gibbs import *
from scipy.fft import fft2,ifft2
J=R.parent/'imaged-july-comparison'
edges=[(484,544,225),(605,669,593),(243,290,588)]
def chart():
    # Combine the 18 USAF bar groups from the existing July localization with the isolated square.
    q=np.arange(-91,92)
    def project_rect(cx,cy,w,h):
        bx=w/P*np.sinc(w*q/P)*np.exp(-2j*np.pi*cx*q/P)
        by=h/P*np.sinc(h*q/P)*np.exp(-2j*np.pi*cy*q/P)
        return by[:,None]*bx[None,:]
    total=project_rect(511.5,181,88,88)
    for a in geo.itertuples():
        thick=a.pitch/2
        span=2.5*a.pitch
        v=(a.lo+a.hi-1)/2
        for u in (a.center-a.pitch,a.center,a.center+a.pitch):
            if a.axis=='X':total+=project_rect(u,v,thick,span)
            else:total+=project_rect(v,u,span,thick)
    return q,total
def run():
    q,rects=chart()
    ix=np.ix_(q%P,q%P)
    x,y=np.meshgrid(q,q)
    real=[];lines=[]
    for k in range(4):
        d=cKDTree(-np.load(I/f'kxy{k}.npy')[:,:97].T*224).query(np.stack([x,y],axis=-1))[0]
        for n in (200,500,1000):
            row=opt.loc[k,n]
            mask=d<=row['Pupil radius']
            path=J/'results'/f'fold{k}'/'SN'/f'{n:04}.npz'
            z=np.load(path)['object'].astype(complex)
            F=fft2(z)
            filtered=np.zeros_like(F)
            filtered[ix]=F[ix]*mask
            synth=np.zeros_like(F)
            synth[ix]=rects*mask*P**2
            ideals=1-ifft2(synth)
            for label,obj in [('original',z),('projected',ifft2(filtered)),('layout',ideals)]:
                im=abs(obj)**2
                im/=im[648:832,416:596].mean()
                for e,(a,b,c) in enumerate(edges):
                    # Model bars have nominal locations from the earlier marker fit, not fixed pixel estimates.
                    edge=c if label!='layout' else (225 if e==0 else geo.loc[names[e]].boundary)
                    curve=np.interp(edge+X,np.arange(P),im[:,a:b].mean(1))
                    info=dict(fold=k,step=n,edge=e,name=names[e],source=label)
                    real.append(dict(**info,**stats(curve),local_peak=np.max(curve[25:39])/curve[-10:].mean()-1))
                    lines.extend([dict(**info,x=x,intensity=y) for x,y in zip(X,curve)])
    a=pd.DataFrame(real);a.to_csv(T/'reprojected.csv',index=False)
    pd.DataFrame(lines).to_csv(T/'reprojected_profiles.csv',index=False)
    print(a.groupby(['source','step'])[['peak','dip','gap','local_peak']].mean().round(4).to_string())
    b=pd.read_csv(T/'gibbs.csv').query("sigma==0 and source=='July'")
    assert np.allclose(b.sort_values(['fold','step','edge']).peak,a[a.source=='original'].peak)
if __name__=='__main__':run()
