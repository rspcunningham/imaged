"""Positive control adapted from the original pair study, without integer rounding of rotated coordinates."""
from base import *
from pairs import setup_pair,truth,camera,H
def calibrated(s,raw,k):
    # Positive control given the support candidates, flat pupil radius and camera background.
    # Regress local beat sinusoids (including detector integration) to recover complex coefficients.
    n=raw.shape[-1]
    x=2*np.pi*(np.arange(n)+.375)/H
    coords=k.astype(np.float64)*H
    def visible(u):return np.linalg.norm(coords+u,axis=1)<=s['cutoff']
    def cos_wave(q):return np.exp(1j*(q[0]*x[None,:]+q[1]*x[:,None]))
    def beat(signal,freq):
        phase=cos_wave(freq).reshape(-1)
        design=np.stack([np.ones(n*n),phase.real,-phase.imag],1)
        _,real,imag=np.linalg.lstsq(design,signal.ravel(),rcond=None)[0]
        return (real+1j*imag)/(2*np.prod(np.sinc(freq/H)/np.sinc(freq/(4*H))))
    centre=np.linalg.norm(coords,axis=1).argmin()
    field=np.sqrt(raw[centre].mean()-s['bg'][centre])
    wave=np.arange(4*n)*2*np.pi/(4*H)
    def component(q,coeff):
        return 2*(coeff*np.exp(1j*(q[0]*wave[None,:]+q[1]*wave[:,None]))).real
    pred=field
    for r,q in zip(s['refs'],s['high']):
        c=beat(raw[visible(0)&visible(r)].mean(0),r)/field
        d=beat(raw[visible(r)&visible(q)].mean(0),q-r)/c.conjugate()
        pred=pred+component(r,c)+component(q,d)
    return pred[24:-24,24:-24]
def main():
    rows=[]
    th=np.deg2rad(45)
    rot=np.array([[np.cos(th),np.sin(th)],[-np.sin(th),np.cos(th)]])
    for seed in range(100000,100128):
        s=setup_pair(seed)
        for key in ('refs','high','k'):s[key]=s[key]@rot
        v=camera(s,0)
        assert np.array_equal(v,camera(s,1))
        k=s['k'].astype('f')/H
        assert np.array_equal(abs(k[0]),abs(k[1]))
        swap=k[0]!=k[1]
        assert np.all(swap.sum(1)==s['hot'])
        y=np.stack([truth(s,j)[24:-24,24:-24] for j in (0,1)])
        z=np.stack([calibrated(s,v,coord) for coord in k])
        err=z-y
        rows.append(dict(seed=seed,changed=int(swap.sum()),max_abs=abs(err).max(),rmse=np.mean(err*err)**.5,gain=np.sum((z[0]-z[1])*(y[0]-y[1]))/np.sum((y[0].astype('d')-y[1])**2)))
    write('control45',rows)
    print('Sign changes',sum(r['changed'] for r in rows),'worst pixel',max(r['max_abs'] for r in rows),'gain',np.mean([r['gain'] for r in rows]))
    assert max(r['max_abs'] for r in rows)<1e-5
if __name__=='__main__':main()
