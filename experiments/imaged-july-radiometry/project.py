"""Project each constrained reconstruction using the original torch forward model."""
from model import *
from imaged.core.forward import SpectralWindow
import sys
D=Path(__file__).resolve().parent
@torch.no_grad()
def process(arm,k,ns):
    path=ROOT/'inputs'/f'fold{k}'
    kx,ky=map(torch.from_numpy,np.load(path/'kxy.npy'))
    y=torch.from_numpy(np.load(path/'observed.npy'))[None,:97]
    train=FPMForwardModel(SpectralWindow(896,224,46),kx[:97]/4,ky[:97]/4)
    held=FPMForwardModel(SpectralWindow(896,224,46),kx[97:]/4,ky[97:]/4)
    dest=D/'cache'/f'fold{k}'/arm
    dest.mkdir(exist_ok=True,parents=True)
    for n in ns:
        f=(ROOT/'results'/f'fold{k}'/'SN' if arm=='SN' else D/'fits'/arm/f'fold{k}')/f'{n:04d}.npz'
        out=dest/f'{n:04d}.npy'
        log=out.with_suffix('.json')
        if not f.exists():continue
        if out.exists() and log.exists() and log.stat().st_mtime>f.stat().st_mtime:continue
        with np.load(f) as d:
            z,p,g,b=[torch.from_numpy(d[key]) for key in ['object','pupil','gains','offsets']]
            ell=float(exact(train,(z[None],p[None],g,b),y))
            delta=abs(ell/d['train_loss'].item()-1)
            assert delta<1.e-5,(arm,k,n,delta)
            raw=raw_pred(held,z[None],p[None])[0].numpy()
            assert raw.shape==(32,224,224) and np.isfinite(raw).all()
            np.save(out,raw)
            log.write_text(json.dumps(dict(arm=arm,fold=k,step=n,ell=ell,relative_difference=delta)))
        print(arm,k,n,'loss replay',delta,flush=True)
if __name__=='__main__':
    for key in sys.argv[1:]:
        process(key[:-1],int(key[-1]),[200,500,1000])
