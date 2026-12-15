"""Pairs of different high frequency gratings with the same unordered camera data.

The 97 illuminations are integer frequency bins. A circular hard pupil passes at
most two of seven plane waves. Two references carry phase from DC, each has
one possible high-frequency sideband. The offset from reference to sideband
is the same in both cases. Reflecting the affected light assignments swaps
the two explanations while leaving every pixel and radial distance unchanged.
"""
import numpy as np
from pathlib import Path
H=144
D=Path(__file__).resolve().parent
O=D/'results'
U,V=np.meshgrid(np.arange(1,46),np.arange(1,46))
R=np.hypot(U,V)

def setup_pair(seed):
    g=np.random.default_rng(520941+seed)
    while True:
        cutoff=g.uniform(15.0,18.6)
        a=int(np.rint(cutoff*g.uniform(1.66,1.85)))
        b=int(np.rint(cutoff*g.uniform(-.15,.15)))
        step=int(np.rint(cutoff*g.uniform(.60,1.02)))
        flip=g.choice([-1,1])
        refs=np.array([[a,flip*b],[b,flip*a]])
        high=refs+[step,flip*step]
        if min(np.linalg.norm(high,axis=1))<=2.12*cutoff:continue
        # Generate the illumination set independently of which candidate is present.
        slots=[(0,0)];bg=[.03]
        for lo,hi,off in [(.73,.97,.03),(1.24,1.57,.004),(1.58,1.89,.002),(1.90,2.20,.0013)]:
            inds=np.argwhere((U>V)&(R>=lo*cutoff)&(R<hi*cutoff))
            for iy,ix in inds[g.choice(len(inds),3,replace=False)]:
                u,v=U[iy,ix],V[iy,ix]
                for s,t in [(u,v),(v,u)]:
                    for x in (-s,s):
                        for y in (-t,t):
                            slots.append((x,y));bg.append(off)
        k=np.array(slots)
        def visible(v):return np.linalg.norm(k+v,axis=1)<=cutoff
        def reaches(q):return visible(q)|visible(-q)
        hot=reaches(high[0])|reaches(high[1])
        if any((visible(r)&visible(0)).sum()<1 or (visible(r)&visible(q)).sum()<2 for r,q in zip(refs,high)):continue
        assert len(set(slots))==len(slots)==97
        assert not np.any(hot&visible(0))
        assert not np.any(reaches(refs[0])&reaches(refs[1]))
        assert not np.any(reaches(high[0])&reaches(refs[1]))
        assert not np.any(reaches(high[1])&reaches(refs[0]))
        # k is minus the frequency selected by the pupil. Reflect about x=±y.
        changed=k.copy(); changed[hot]=flip*k[hot,::-1]
        assert set(map(tuple,k))==set(map(tuple,changed))
        assert np.array_equal((k**2).sum(1),(changed**2).sum(1))
        order=g.permutation(97)
        phases=g.uniform(-np.pi,np.pi,3)
        base=g.uniform(.48,.57)
        ref_amp=g.uniform(.102,.135)
        detail_amp=g.uniform(.095,.14)
        return dict(seed=seed,k=np.stack([k,changed])[:,order],bg=np.array(bg)[order],
                    refs=refs,high=high,phases=phases,base=base,ref_amp=ref_amp,
                    detail_amp=detail_amp,cutoff=cutoff,hot=hot[order])

def waves(s,j):
    # Positive and negative frequency coefficients of the real-valued object.
    p=s['phases']; fr=np.vstack([s['refs'],s['high'][j]])
    phi=np.r_[p[:2],p[j]+p[-1]]
    c=np.array([s['ref_amp'],s['ref_amp'],s['detail_amp']])*.5*np.exp(1j*phi)
    return np.vstack([[0,0],fr,-fr]),np.r_[s['base'],c,c.conj()]

def truth(s,j,n=24):
    f,c=waves(s,j)
    x=np.arange(n*4)*2*np.pi/(4*H)
    return (np.exp(1j*x[:,None]*f[:,1])@(c[:,None]*np.exp(1j*f[:,0,None]*x))).real.astype('f')

def camera(s,j,n=24):
    f,c=waves(s,j)
    seen=np.linalg.norm(s['k'][j][:,None]+f,axis=-1)<=s['cutoff']
    assert seen.sum(1).max()==2
    y=s['bg']+seen@np.abs(c)**2
    out=np.broadcast_to(y[:,None,None],(97,n,n)).copy()
    x=2*np.pi*(np.arange(n)+.375)/H
    for l,r in [(1,0),(2,0),(4,0),(5,0),(3,1+j),(6,4+j)]:
        ix=seen[:,l]&seen[:,r]
        diff=f[l]-f[r]
        # Analytic average over a square of four by four object samples.
        scale=np.prod(np.sinc(diff/H)/np.sinc(diff/(4*H)))
        value=2*scale*c[l]*c[r].conj()
        out[ix]+=(value*np.exp(1j*(diff[0]*x[None,:]+diff[1]*x[:,None]))).real
    return out.astype('f')

def pair(i,n=24):
    s=setup_pair(i)
    raw=camera(s,0,n)
    twin=camera(s,1,n)
    assert np.array_equal(raw,twin)
    assert raw.min()>0
    y=np.stack([truth(s,j,n) for j in range(2)])
    assert y.min()>=0 and y.max()<=1
    return raw,(s['k'].astype('f')/H),y,s

def verify_fft(i):
    import torch
    from optics import FPMForwardModel,fw
    stack,k,t,s=pair(i,H)
    v=fw.window.coords(); pupil=(torch.hypot(v[:,None],v[None,:])<=s['cutoff']).float()
    assert torch.isfinite(pupil).all()
    ys=[]
    for j in range(2):
        xx,yy=torch.from_numpy(k[j].T.copy())/4
        op=FPMForwardModel(fw.window,xx,yy)
        z=op.windowed_spectra(torch.from_numpy(t[j])[None].to(torch.complex64),slice(None))
        result=op.capture_intensity(z*pupil[None,None])[0].numpy()+s['bg'][:,None,None]
        err=float(abs(result-stack).max())
        print(i,j,'full forward max discrepancy',err)
        assert err<5e-6
        ys.append(result)
    print(i,'independent twin discrepancy',abs(ys[0]-ys[1]).max())
    assert np.max(abs(ys[0]-ys[1]))<5e-6
    # Independent check of which of the two known candidate frequencies is present.
    for j in range(2):
        score=[]
        for q in s['high']:
            light=np.linalg.norm(s['k'][j]+q,axis=1)<=s['cutoff']
            score.append(np.std(ys[j][light],axis=(1,2)).max())
        assert np.argmax(score)==j
        print('modulation for candidate A and B',np.round(score,5))

if __name__=='__main__':
    for i in (100000,100017,100073):verify_fft(i)
    for i in range(128):
        v,k,t,s=pair(100000+i)
        assert np.array_equal(np.sum(k[0]**2,1),np.sum(k[1]**2,1))
    print('128 evaluation pairs passed')
