"""Generated training scenes. No chart or known target masks enter this generator."""
from model import *
import time
import os
DATA=Path(os.environ.get('INVERSE_CACHE','/tmp/imaged-inverse-scenes'))
ntrain=80
ntest=8
def scene(seed):
    rng=np.random.default_rng(41270+seed)
    u=rng.uniform
    base=u(.42,.68)
    a=np.full((G,G),base,'f')
    ph=np.zeros_like(a)
    # Random opaque, gray, phase and mixed objects, no chart locations or line triplets.
    for _ in range(60):
        cx,cy=rng.integers(19,G-19,size=2)
        rw,rh=u(3,45),u(3,45)
        rr=int(np.hypot(rw,rh)+32)
        roi=np.s_[max(0,cy-rr):min(G,cy+rr+1),max(0,cx-rr):min(G,cx+rr+1)]
        yy,xx=np.indices(a[roi].shape,dtype='f')
        yy+=roi[0].start-cy;xx+=roi[1].start-cx
        t=u(0,np.pi) if rng.random()<.5 else 0.
        c,s=np.cos(t),np.sin(t)
        dist=np.hypot(xx,yy)-rw if rng.random()<.26 else np.maximum(abs(c*xx+s*yy)-rw,abs(c*yy-s*xx)-rh)
        ty=rng.random()
        interior=dist<0
        if ty<.22:ph[roi][interior]=u(-.9,.9)
        if ty>=.1:
            a[roi][interior]=base*(u(.02,.94) if ty<.42 else 1e-5)
            if rng.random()<.25:
                # Some true shoulders, so assuming every bright rim is wrong also costs loss.
                m=(dist>=0)&(dist<25)
                ratio=np.sqrt(1+u(.08,.36)*np.exp(-.5*((dist[m]-u(3,11))/u(2,6))**2))
                a[roi][m]=np.minimum(.95,a[roi][m]*ratio)
    return torch.from_numpy(a),torch.from_numpy(ph)
if __name__=='__main__':
    DATA.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    t=time.perf_counter()
    for i in range(ntrain+ntest):
        name=DATA/f'{i:03}.npz'
        if name.exists():continue
        a,p=scene(i)
        ytrain=render(a,torch.exp(1j*p))
        fn=DATA/'stage.npz'
        np.savez(fn,signal=(ytrain+.01).sqrt().numpy(),a=a.numpy())
        fn.replace(name)
        if i%8==0 or i==ntrain+ntest-1:print(i,round(time.perf_counter()-t,2),flush=True)
