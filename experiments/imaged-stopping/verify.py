"""Independent full-grid checks and comparisons to the previous 200-step study."""
from pathlib import Path
import argparse, json, csv
import numpy as np
import torch
from fit import SCALE, data
from imaged.core.synthetic import synthesize_captures
HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('study',type=Path)
    p.add_argument('--results',type=Path,required=True)
    p.add_argument('--folds',nargs='+',type=int,default=range(4))
    p.add_argument('--out',type=Path,default=HERE/'tables')
    p.add_argument('--previous',type=Path,default=HERE.parent/'imaged-no-ring3'/'results')
    args=p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    for k in args.folds:
        rows=[]
        root=args.results/f'fold{k}'
        meta=json.loads((root/'meta.json').read_text())
        train,held,scale=data(args.study,meta)
        assert scale==meta['train_scale']
        assert set(meta['withhold']).isdisjoint(meta['fit'])
        assert len([s for s in train.manifest.captures if str(s.filename).startswith('dark')])==6
        assert all('imG-03-' not in str(s.filename) and 'darkG-03.npy'!=str(s.filename) for s in train.manifest.captures+held.manifest.captures)
        y=np.load(root/'observed.npy')
        np.testing.assert_array_equal(y[:97],train.captures.numpy())
        np.testing.assert_array_equal(y[97:],held.captures.numpy())
        ks=[torch.cat([getattr(t,field) for t in [train,held]]).double() for field in ['illumination_kx','illumination_ky']]
        ids=[0]+[97+next(j for j,name in enumerate(meta['withhold']) if int(name[4:6])==ring) for ring in [1,2,4,5,6]]
        names=meta['fit']+meta['withhold']
        for step in [0,100,200,500,1000]:
            folder=root/f'step{step:04d}'
            params=np.load(folder/'fit.npz')
            z=torch.from_numpy(params['object']).to(torch.complex128)
            w=torch.from_numpy(params['pupil'])
            half=w.shape[0]//2
            pos=torch.arange(-half,half).roll(half)
            pupil=torch.zeros_like(z)
            pupil[pos[:,None],pos[None,:]]=w.to(z.dtype)
            torch.set_default_dtype(torch.float64)
            exact=synthesize_captures(z,pupil,ks[0][ids],ks[1][ids],SCALE).numpy()
            torch.set_default_dtype(torch.float32)
            stored=np.load(folder/'raw.npy',mmap_mode='r')[ids].astype(float)
            rel=np.linalg.norm(exact-stored,axis=(1,2))/np.linalg.norm(exact,axis=(1,2))
            assert rel.max()<1e-4
            for i,value in zip(ids,rel,strict=True):
                rows.append(dict(fold=k,step=step,filename=names[i],relative_l2=value,comparison='direct'))
        if args.previous and args.previous.exists():
            prior=args.previous/f'fold{k}'
            np.testing.assert_array_equal(np.load(prior/'held.npy'),y[97:])
            ref=np.load(prior/'learned'/'pred.npy').astype(float)
            raw=np.load(root/'step0200'/'raw.npy',mmap_mode='r')[97:]
            rel=np.linalg.norm(ref-raw,axis=(1,2))/np.linalg.norm(ref,axis=(1,2))
            assert rel.max()<1e-4
            for name,value in zip(meta['withhold'],rel,strict=True):
                rows.append(dict(fold=k,step=200,filename=name,relative_l2=value,comparison='previous'))
        with (args.out/f'check{k}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        print(k,len(rows),max(a['relative_l2'] for a in rows),flush=True)
if __name__=='__main__':
    main()
