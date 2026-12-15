"""Fourier decomposition of late intensity changes, retaining signs and phases."""
import numpy as np
from scipy.fft import fft2
import pandas as pd
from spatial import R,T,EDGES,EDGE_NAMES,intensity,N
F=np.fft.fftfreq(N)*N
BINS=np.rint(np.hypot(F[:,None],F[None,:])).astype(int).ravel()
def radial(q):
    return np.bincount(BINS,weights=q.real.ravel())/(N*N)
def masks(im):
    # At each strip hold x fixed. Subtract the same white reference.
    peak=np.zeros((3,N,N))
    contrast=peak.copy()
    for i,(a,b,y) in enumerate(EDGES):
        trace=im[y:y+25,a:b].mean(axis=1)
        hi=trace[:14].argmax()
        lo=trace[12:25].argmin()+12
        peak[i,y+hi,a:b]=1/(b-a)
        contrast[i]=peak[i]
        contrast[i,y+lo,a:b]-=1/(b-a)
        peak[i,648:832,416:596]-=1/(184*180)
    return {'peak':peak,'contrast':contrast}
def attr(k,arm):
    a,b,c=[intensity(k,arm,i) for i in [200,500,1000]]
    fa,fc=fft2(a),fft2(c)
    out=[]
    ma,mb,mc=map(masks,(a,b,c))
    for tag in ['peak','contrast']:
        for pos in ['fixed500','own']:
            for i,name in enumerate(EDGE_NAMES):
                v,w=(mb[tag][i],mb[tag][i]) if pos=='fixed500' else (ma[tag][i],mc[tag][i])
                q0=radial(fa*fft2(v).conj())
                q1=radial(fc*fft2(w).conj())
                assert np.isclose(q0.sum(),(a*v).sum(),atol=1e-10)
                assert np.isclose(q1.sum(),(c*w).sum(),atol=1e-10)
                for r,(u,t) in enumerate(zip(q0,q1)):
                    out.append(dict(fold=k,arm=arm,position=pos,metric=tag,edge=name,radius=r,
                         early=u,late=t,delta=t-u))
    return pd.DataFrame(out)
def bins(df):
    key=['arm','metric','position']
    spec=df.groupby(key+['radius'],as_index=False)[['early','late','delta']].mean()
    # Descriptive windows motivated by the two modes in the blank patches.
    spec['range']=pd.cut(spec.radius,[-1,25,36,46,50,60,82,112,1000],
        labels=['0–25','26–36','37–46','47–50','51–60','61–82','83–112','113+'])
    bands=spec.groupby(key+['range'],observed=True,as_index=False)[['early','late','delta']].sum()
    bands['fraction']=bands.delta/bands.groupby(key).delta.transform('sum')
    return spec,bands
def run():
    df=pd.concat([attr(k,a) for a in ['SN','DS'] for k in range(4)],ignore_index=True)
    df.to_csv(T/'spectral_attribution.csv.gz',index=False)
    spec,bands=bins(df)
    spec.to_csv(T/'contributions.csv',index=False)
    bands.to_csv(T/'bands.csv',index=False)
    print(bands[bands.metric=='peak'].round(4).to_string(index=False))
    check=pd.read_csv(T/'pooled.csv').set_index(['arm','step'])
    for a in ['SN','DS']:
        for tag,j in [('early',200),('late',1000)]:
            p=bands[(bands.metric=='peak')&(bands.arm==a)&(bands.position=='own')][tag].sum()
            assert abs(p-check.loc[(a,j),'halo'])<1e-8
if __name__=='__main__':run()
