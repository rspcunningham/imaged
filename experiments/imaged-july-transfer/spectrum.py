"""Estimate complex response and phase agreement with the registered chart."""
from common import *
from scipy.spatial import cKDTree
from functools import lru_cache
yy,xx=np.ogrid[:N,:N]
M=masks(xx,yy)
q=np.arange(-100,101)
ky,kx=np.meshgrid(q,q,indexing='ij')
rad=np.hypot(kx,ky)
inside=rad<100
r=rad[inside]
ij=(ky[inside]%N,kx[inside]%N)
opt=pd.read_csv(I/'support.csv').set_index(['fold','step'])
BF=opt['Inner support limit'].mean()
OUT=opt['Outer support limit'].mean()
def aperture(k,n):
    d=cKDTree(-np.load(I/f'kxy{k}.npy').T*224).query(np.stack([kx[inside],ky[inside]],axis=1))[0]
    return d<=opt.loc[k,n]['Pupil radius']
def fourier(u):return fft2(u)[ij]
def ifourier(f):
    v=np.zeros((N,N),complex)
    v[ij]=f
    return ifft2(v)
def getref(name='bf',**kw):
    return reference(pd.read_csv(T/(name+'.csv')),**kw)
def metrics(X,Y,group,weights=1.):
    def sums(v):
        return np.bincount(group,weights=weights*v)
    xy=X.conj()*Y
    p=sums(abs(X)**2)
    s=sums(abs(Y)**2)
    cross=sums(xy.real)+1j*sums(xy.imag)
    h=cross/p
    az=abs(xy)
    res=np.maximum(0.,s-abs(cross)**2/p)
    return dict(real=h.real,imag=h.imag,mod=abs(h),angle=np.angle(h,deg=True),
                coherence=abs(cross)/np.sqrt(p*s),rms=np.sqrt(s/p),unmatched=np.sqrt(res/p),
                phase_cos=cross.real/sums(az),angle_mae=sums(abs(np.angle(xy,deg=True))*az)/sums(az),
                phase_cos_x=sums(abs(X)**2*np.cos(np.angle(xy)))/p,
                modes=sums(np.ones_like(p[group])),xpower=p/N**4,ypower=s/N**4,
                y_per_mode=s/sums(np.ones_like(p[group]))/N**4)
def measure(X,Y,metadata,axis='all',bins=4):
    if axis=='all':ix=np.ones(len(r),bool)
    elif axis=='x':ix=abs(kx[inside])>=abs(ky[inside])
    else:ix=abs(kx[inside])<abs(ky[inside])
    if axis=='y':ix&=(r>=1.)
    bands=(r[ix]//bins).astype(int)
    u=metrics(X[ix],Y[ix],bands)
    return pd.DataFrame(dict(**metadata,axis=axis,low=np.arange(len(u['real']))*bins,**u))
@lru_cache(None)
def variant(name):
    variants={'shiftx+':dict(dx=2),'shiftx-':dict(dx=-2),'shifty+':dict(dy=2),'shifty-':dict(dy=-2),
        '45duty':dict(duty=.45),'55duty':dict(duty=.55),'scale-':dict(scale=.97),'scale+':dict(scale=1.03),
        'tilt+':dict(angle=.02),'tilt-':dict(angle=-.02)}
    if name in variants:return fourier(getref(**variants[name])*M['full'])
    if name in M:return fourier(getref()*M[name])
    return fourier(getref(name)*M['full'])
def spectra():
    frames=[];detail=[]
    variants=['shiftx+','shiftx-','shifty+','shifty-','45duty','55duty','scale-','scale+','tilt+','tilt-','recon','bfscale','reconscale']
    orig=getref()
    F=fourier(orig)
    for k in range(4):
        zs={n:obj(k,n) for n in steps}
        for n in steps+[800]:
            if n==800:
                ys=dict(field=zs[1000]-zs[200],amplitude=abs(zs[1000])-abs(zs[200]),intensity=abs(zs[1000])**2-abs(zs[200])**2)
            else:
                ys=dict(field=zs[n]-1,amplitude=abs(zs[n])-1,intensity=abs(zs[n])**2-1)
            for signal,u in ys.items():
                meta=dict(fold=k,step=n,signal=signal)
                for name in (M if signal=='field' else ['full','no86','no9','no86or9']):
                    Y=fourier(M[name]*u)
                    for v in ([name]+variants if name=='full' and signal=='field' else [name]):
                        X=variant(v)
                        row=dict(**meta,method=v)
                        frames.append(measure(X,Y,row))
                        if v in ['full','no86','no9','no86or9']:
                            detail.append(measure(X,Y,row,bins=1))
                            if v=='full':
                                for ax in ('x','y'):frames.append(measure(X,Y,row,axis=ax))
            if n!=800:
                pupil=aperture(k,n)
                for label,H in [('union',1),('stepHalf',np.where(r>=BF,.5,1)),('stepDouble',np.where(r>=BF,2.,1)),('phase45',np.exp(1j*np.pi/4*(r>=BF)))]:
                    control=ifourier(F*pupil*H)
                    Y=fourier(M['full']*control)
                    row=dict(fold=k,step=n,signal='control',method=label)
                    frames.append(measure(variant('full'),Y,row))
                    detail.append(measure(variant('full'),Y,row,bins=1))
        print('fold',k,flush=True)
    df=pd.concat(frames)
    for name,frame in [('bands',df),('fine',pd.concat(detail))]:
        frame[frame.step!=800].to_csv(T/(name+'.csv'),index=False)
        frame[frame.step==800].drop(columns='step').to_csv(T/(name+'_change.csv'),index=False)
    print(df.query('method=="full" and signal=="field" and axis=="all" and step!=800').groupby(['low','step'])[['real','imag','mod','rms','angle_mae','coherence']].mean().unstack().round(2).to_string())
if __name__=='__main__':spectra()
