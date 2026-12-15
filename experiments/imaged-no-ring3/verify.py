"""Verify ring exclusion, input preprocessing and predicted images on the original data."""
from pathlib import Path
import argparse
import csv
import json

import numpy as np
import torch

from fit import TOP, LEFT, SIZE, SCALE, data
from imaged.core.synthetic import synthesize_captures
from imaged.data.preprocess import preprocess_study_data


def verify_split(fit, held, scale, folder, split):
    info = json.loads((folder/'views.json').read_text())
    assert [str(c.filename) for c in held.capture_metadata] == info['withhold'] == split['withhold']
    assert [str(c.filename) for c in fit.capture_metadata] == info['fit'] == split['fit']
    assert info['max_train'] == scale
    assert len(info['fit'])==97 and len(info['withhold'])==32
    assert set(info['fit']).isdisjoint(info['withhold'])
    led_ids = [int(n[4:6]) for n in info['fit']]
    assert np.bincount(led_ids).tolist()==[1,6,9,0,18,27,36]
    assert np.bincount([int(n[4:6]) for n in info['withhold']]).tolist()==[0,2,3,0,6,9,12]
    for study in (fit,held):
        names=[str(c.filename) for c in study.manifest.captures]
        assert set(n for n in names if n.startswith('dark'))=={f'darkG-{i:02}.npy' for i in [0,1,2,4,5,6]}
        assert not any(n.startswith('imG-03-') for n in names)
    np.testing.assert_array_equal(np.load(folder/'held.npy'), held.captures.numpy())
    return info


def verify_images(folder,held,info,paths):
    results = []
    for record in paths:
        mode=record.parent.name
        params=np.load(record.parent/'parameters.npz')
        gains,offsets=params['gains'],params['offsets']
        assert gains.shape==offsets.shape==(97,)
        assert np.isfinite(gains).all() and np.all(gains>0)
        assert np.isfinite(offsets).all() and np.all(offsets>=0)
        if mode=='zero':
            assert np.all(offsets==0)
        if mode=='ring':
            assert len(set(offsets.tolist()))==6
            labels=np.array([int(n[4:6]) for n in info['fit']])
            assert all(np.ptp(offsets[labels==i])==0 for i in set(labels))
        obj=torch.from_numpy(np.load(record.parent/'object.npy')).to(torch.complex128)
        window=torch.from_numpy(params['pupil_window'])
        size=window.shape[0]//2
        index=torch.arange(-size,size).roll(size)
        pupil=torch.zeros_like(obj)
        pupil[index[:,None],index[None,:]]=window.to(pupil.dtype)
        pred=np.load(record.parent/'pred.npy',mmap_mode='r')
        assert pred.shape==(32,SIZE,SIZE)
        torch.set_default_dtype(torch.float64)
        # Use a full object-sized FFT in double precision on every held-out view.
        try:
            for start in range(0,32,4):
                s=slice(start,start+4)
                expected=synthesize_captures(obj,pupil,held.illumination_kx[s].double(),
                                             held.illumination_ky[s].double(),SCALE).numpy()
                rel=np.linalg.norm(expected-pred[s].astype(float),axis=(1,2))/np.linalg.norm(expected,axis=(1,2))
                assert np.max(rel)<1e-4
                for name,err in zip(info['withhold'][s],rel,strict=True):
                    results.append(dict(fold=info['fold'],mode=mode,filename=name,relative_l2=float(err)))
        finally:
            torch.set_default_dtype(torch.float32)
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    here=Path(__file__).resolve().parent
    parser.add_argument('study',type=Path)
    parser.add_argument('--results',type=Path,default=here/'results')
    parser.add_argument('--folds',type=int,nargs='+',default=range(4))
    args=parser.parse_args()
    splits=json.loads((here/'splits.json').read_text())['folds']
    torch.set_num_threads(1)
    assert len({v for s in splits for v in s['withhold']})==128
    for fold in args.folds:
        split=splits[fold]
        folder=args.results/f'fold{fold}'
        fit,held,scale=data(args.study,split)
        info=verify_split(fit,held,scale,folder,split)
        raw=[torch.tensor(np.load(args.study/'captures'/c.filename,mmap_mode='r')[
                TOP:TOP+SIZE,LEFT:LEFT+SIZE].astype('float32')) for c in fit.manifest.captures]
        _, img, kx, ky = preprocess_study_data(fit.manifest,raw,crop_offset=(TOP,LEFT))
        torch.testing.assert_close(img,fit.captures,rtol=0,atol=0)
        torch.testing.assert_close(kx,fit.illumination_kx,rtol=0,atol=0)
        torch.testing.assert_close(ky,fit.illumination_ky,rtol=0,atol=0)
        paths=sorted(folder.glob('*/fit.json'))
        assert {p.parent.name for p in paths}=={'zero','ring','learned'}
        results=verify_images(folder,held,info,paths)
        assert len(results)==96
        with (folder/'simulation_check.csv').open('w',newline='') as out:
            writer=csv.DictWriter(out,fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        print(folder.name,'matched training preprocessing, max train',scale,'max relative L2',max(r['relative_l2'] for r in results),flush=True)


if __name__=='__main__':
    main()
