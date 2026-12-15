"""Independent full PyTorch forward replay and projection of unseen measurements."""
from engine import *
import json,sys,time
torch.set_num_threads(1)
@torch.no_grad()
def project(f):
    dest=f.with_suffix('.check')
    if "--force" not in sys.argv and dest.exists() and dest.stat().st_mtime>f.stat().st_mtime:return
    k=f.parent.parent.name
    y=torch.from_numpy(np.load(D/'inputs'/k/'observed.npy')[:M])
    d=np.load(f)
    z,p,g,b,shifts=[torch.from_numpy(d[n]) for n in ['object','pupil','gains','offsets','shifts']]
    assert len(shifts)==129
    raw=render(z,p,shifts,32)
    ell=loss(y,raw[:M],g,b)
    diff=abs(ell.item()/d['train_loss'].item()-1)
    assert diff<1.e-5,(f,diff)
    # Use common illumination convention for all synthetic and measured BF arc checks.
    out=f.with_suffix('.projection.npy')
    np.save(out,torch.cat([raw[:16],raw[M:]],0).numpy())
    dest.write_text(json.dumps({'loss':float(ell),'relative_difference':diff}))
    print('reprojection',f,round(diff,9),flush=True)
if __name__=='__main__':
    while True:
        files=sorted((D/'fits').glob('fold*/*/*.npz'))
        for f in files:
            if f.stem.isdigit():project(f)
        if '--watch' not in sys.argv or sum(1 for _ in (D/'fits').glob('fold*/*/done'))>=32:break
        time.sleep(20)
