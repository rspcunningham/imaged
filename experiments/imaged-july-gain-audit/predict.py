"""Replay saved fields on July ring 4 with unit gain and zero background."""
from pathlib import Path
import numpy as np, json, sys, torch
D=Path(__file__).resolve().parent
J=D.parent/'imaged-july-comparison'
R=D.parent/'imaged-july-radiometry'
sys.path[:0]=[str(J),str(J/'vendor/src')]
from model import FPMForwardModel,raw_pred
from imaged.core.forward import SpectralWindow
torch.set_num_threads(1)
out=Path(sys.argv[1])
out.mkdir(exist_ok=True,parents=True)
with torch.no_grad():
    for k in range(4):
        src=J/'inputs'/f'fold{k}'
        meta=json.loads((src/'meta.json').read_text())
        names=np.array(meta['fit']+meta['withhold'])
        assert not any(n.startswith('imG-03-') for n in names)
        ix=np.flatnonzero(np.char.startswith(names,'imG-04-'))
        assert len(ix)==24 and sum(ix<97)==18
        kx,ky=map(torch.from_numpy,np.load(src/'kxy.npy'))
        y=np.load(src/'observed.npy')[ix]
        f=FPMForwardModel(SpectralWindow(896,224,46),kx[ix]/4,ky[ix]/4)
        tr=FPMForwardModel(SpectralWindow(896,224,46),kx[:97]/4,ky[:97]/4)
        obs=torch.from_numpy(np.load(src/"observed.npy")[:97])
        for arm in (['paired','SN','geometry'] if k==0 else ['paired','SN']):
            base=J/'results'/f'fold{k}'/'SN' if arm=='SN' else R/'fits'/arm/f'fold{k}'
            for n in [1000,500,200]:
                with np.load(base/f'{n:04}.npz') as a:
                    z,p=[torch.from_numpy(a[key])[None] for key in ['object','pupil']]
                    g,b=a['gains'].astype('float64'),a['offsets'].astype('float64')
                raw=raw_pred(f,z,p)[0].numpy()
                pred=raw_pred(tr,z,p)[0]
                assert np.max(np.abs(pred.numpy()[ix[:18]]-raw[:18]))<2.e-6
                pred=pred*torch.tensor(g[:,None,None])+torch.tensor(b[:,None,None])
                loss=float(((torch.sqrt(pred+.01)-torch.sqrt((obs+.01).clamp_min(0)))**2).mean())
                with np.load(base/f"{n:04}.npz") as a: assert abs(loss/a["train_loss"].item()-1)<2e-5
                bf=np.exp(np.mean(np.log(g[:16])))
                np.savez(out/f'{k}_{arm}_{n}.npz',names=names[ix],u=raw*bf,y=y,g=g[ix[:18]]/bf,b=b[ix[:18]],bf=bf)
