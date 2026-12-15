"""Pack calibrated inputs and snapshots, or reproduce forward projections without a refit."""
import argparse
import json
import time
from pathlib import Path
import zipfile
import numpy as np
import torch
from imaged.core.forward import FPMForwardModel,SpectralWindow
from fit import data, SCALE

def pack(source,study,dest,watch):
    with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for k in range(4):
            fold=source/f'fold{k}'
            def wait(filename):
                if watch:
                    while not filename.exists():time.sleep(2)
            wait(fold/'meta.json')
            meta=json.loads((fold/'meta.json').read_text())
            t,h,scale=data(study,meta)
            assert scale==meta['train_scale']
            np.testing.assert_array_equal(np.load(fold/'observed.npy'),torch.cat((t.captures,h.captures)).numpy())
            ks=np.stack([torch.cat([getattr(x,key) for x in (t,h)]).numpy() for key in ('illumination_kx','illumination_ky')])
            with z.open(f'fold{k}/kxy.npy','w') as f:
                np.save(f,ks)
            for target in ['meta.json','observed.npy']:
                z.write(fold/target,f'fold{k}/'+target)
            for step in meta['steps']:
                snap=fold/f'step{step:04d}'
                wait(snap/'ready')
                z.write(snap/'fit.npz',f'fold{k}/{snap.name}/fit.npz')
                z.write(snap/'ready',f'fold{k}/{snap.name}/ready')
            z.write(fold/'objective.csv',f'fold{k}/objective.csv')
            print('Packed fold',k,flush=True)

@torch.no_grad()
def project(fold,ks,steps,check):
    max_diff=0.
    fw=None
    for step in steps:
        snap=fold/f'step{step:04d}'
        with np.load(snap/'fit.npz') as f:
            obj=torch.from_numpy(f['object'][None])
            pupil=torch.from_numpy(f['pupil'][None,None])
        if fw is None:
            win=SpectralWindow(obj.shape[-1],obj.shape[-1]//SCALE,pupil.shape[-1]//2)
            fw=[FPMForwardModel(win,*[torch.from_numpy(v[sel])/SCALE for v in ks]) for sel in (slice(0,97),slice(97,None))]
        out=np.concatenate([m.capture_intensity(pupil*m.windowed_spectra(obj,slice(None)))[0].numpy() for m in fw])
        assert out.shape==(129,224,224)
        if check:
            a=np.load(snap/'raw.npy')
            rel=np.linalg.norm((a-out).reshape(129,-1),axis=1)/np.linalg.norm(a.reshape(129,-1),axis=1)
            max_diff=max(max_diff,float(rel.max()))
            assert max_diff<1e-5
        else:
            np.save(snap/'raw.npy',out)
    print(fold,len(steps),'checkpoints',('max relative difference '+str(max_diff)) if check else 'exported',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    p.add_argument('--pack',type=Path)
    p.add_argument('--study',type=Path)
    p.add_argument('--watch',action='store_true')
    p.add_argument('--check',action='store_true')
    p.add_argument('--folds',type=int,nargs='+',default=range(4))
    args=p.parse_args()
    if args.pack:
        pack(args.results,args.study,args.pack,args.watch)
    else:
        for k in args.folds:
            fold=args.results/f'fold{k}'
            meta=json.loads((fold/'meta.json').read_text())
            if args.study:
                t,h,_=data(args.study,meta)
                ks=np.stack([torch.cat([getattr(x,key) for x in (t,h)]).numpy() for key in ('illumination_kx','illumination_ky')])
            else:ks=np.load(fold/'kxy.npy')
            project(fold,ks,meta['steps'],args.check)
