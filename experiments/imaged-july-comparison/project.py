"""Recompute training objective and predict unseen LEDs using ImAGeD's torch model."""
from pathlib import Path
import argparse, json, os, time
import numpy as np
import torch
from imaged.core.forward import FPMForwardModel,SpectralWindow
from model import ROOT, exact, raw_pred

@torch.no_grad()
def run(cache, complete=False):
    checks=[]
    for k in range(4):
        path=ROOT/'inputs'/f'fold{k}'
        kx,ky=map(torch.from_numpy,np.load(path/'kxy.npy'))
        y=torch.from_numpy(np.load(path/'observed.npy'))[None,:97]
        fw=FPMForwardModel(SpectralWindow(896,224,46),kx[:97]/4,ky[:97]/4)
        held=FPMForwardModel(SpectralWindow(896,224,46),kx[97:]/4,ky[97:]/4)
        for arm in (['SN','DS','SS','DN','replay'] if k==0 else ['SN','DS']):
            dest=cache/f'fold{k}'/arm
            dest.mkdir(parents=True,exist_ok=True)
            for step in [200,500,1000]:
                f=ROOT/'results'/f'fold{k}'/arm/f'{step:04}.npz'
                if not f.exists():
                    if complete:raise FileNotFoundError(f)
                    continue
                out=dest/f'{step:04}.npy'
                log=out.with_suffix('.json')
                if log.exists() and out.exists() and log.stat().st_mtime>f.stat().st_mtime:
                    checks.append(json.loads(log.read_text()))
                    continue
                with np.load(f) as d:
                    z,p,g,b=[torch.from_numpy(d[key]) for key in ['object','pupil','gains','offsets']]
                    ell=float(exact(fw,(z[None],p[None],g,b),y))
                    train=float(d['train_loss'])
                    diff=abs(ell/train-1)
                    assert diff<1e-5, (f,ell,train)
                    r=raw_pred(held,z[None],p[None])[0].numpy()
                    assert r.shape==(32,224,224) and np.isfinite(r).all()
                    np.save(out,r)
                    data=dict(fold=k,arm=arm,step=step,original_forward=ell,train=train,relative_error=diff)
                    log.write_text(json.dumps(data))
                    checks.append(data)
                    print(k,arm,step,'train',ell,'relative difference',diff,flush=True)
    if complete:assert len(checks)==33
    (ROOT/'tables'/'projection_check.json').write_text(json.dumps(checks,indent=2))
    print('Training losses verified',len(checks),'max relative error',max(r['relative_error'] for r in checks))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache',type=Path,default=ROOT/'cache')
    ap.add_argument('--complete',action='store_true')
    args=ap.parse_args()
    run(args.cache,args.complete)
