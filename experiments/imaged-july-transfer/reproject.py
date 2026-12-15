"""Optional held-out reprojection. Run with ImAGeD torch environment and July comparison directory."""
from pathlib import Path
import numpy as np,sys
R=Path(__file__).resolve().parent
J=R.parent/'imaged-july-comparison'
sys.path.insert(0,str(J/'vendor'/'src'))
from imaged.core.forward import FPMForwardModel,SpectralWindow
import torch
@torch.no_grad()
def write(cache):
    cache.mkdir(exist_ok=True,parents=True)
    for k in range(4):
        path=J/'inputs'/f'fold{k}'
        kx,ky=map(torch.from_numpy,np.load(path/'kxy.npy'))
        held=FPMForwardModel(SpectralWindow(896,224,46),kx[97:]/4,ky[97:]/4)
        with np.load(J/'results'/f'fold{k}'/'SN'/'1000.npz') as d:
            p=torch.from_numpy(d['pupil'])[None]
            z=d['object'].astype(complex)
        def normalized(z):
            w=z[648:832,416:596]
            return z*np.exp(-1j*np.angle(w.mean()))/np.sqrt((abs(w)**2).mean())
        v=normalized(z)
        u=normalized(np.load(R/'inputs'/f'z{k}_200.npy').astype(complex))
        U,V=map(np.fft.fft2,(u,v))
        f=np.rint(np.fft.fftfreq(len(u))*len(u))
        r=np.hypot(f[:,None],f)
        def save(a,key):
            t=torch.from_numpy(a.astype('complex64'))[None]
            pred=held.capture_intensity(held.windowed_spectra(t,slice(None))*p[:,None])[0].numpy()
            assert pred.shape==(32,224,224) and np.isfinite(pred).all()
            np.save(cache/f'f{k}_{key}.npy',pred)
            if key=='base':
                old=J/'cache'/f'fold{k}'/'SN'/'1000.npy'
                if old.exists():assert np.allclose(pred,np.load(old),atol=1e-7)
        save(z,'base')
        for l,h in [(40,44),(44,48),(48,52),(40,60)]:
            m=(r>=l)&(r<h)
            for op in (['both','magnitude','phase','scale'] if l==44 or h==60 else ['both']):
                new=V.copy()
                if op=='both':new[m]=U[m]
                if op=='magnitude':new[m]=abs(U[m])*np.exp(1j*np.angle(V[m]))
                if op=='phase':new[m]=abs(V[m])*np.exp(1j*np.angle(U[m]))
                if op=='scale':new[m]*=np.linalg.norm(U[m])/np.linalg.norm(V[m])
                a=np.fft.ifft2(new)
                save(a,f'{l}-{h}_{op}')
        print(k,flush=True)
if __name__=='__main__':write(Path(sys.argv[1]))
