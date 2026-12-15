"""Check preprocessing and validate sample held-out predictions using full-grid simulation."""
from pathlib import Path
import argparse
import json

import numpy as np
import torch

from fit import TOP, LEFT, SIZE, SCALE, data
from imaged.core.synthetic import synthesize_captures
from imaged.data.preprocess import preprocess_study_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument('study', type=Path)
    parser.add_argument('--results', type=Path, default=here/'results')
    args = parser.parse_args()
    splits = json.loads((here/'splits.json').read_text())
    assert len({v for s in splits['folds'] for v in s['withhold']}) == 144
    torch.set_num_threads(1)
    for split in splits['folds']:
        folder = args.results / f"fold{split['fold']}"
        if not folder.is_dir():
            continue
        fit, held, scale = data(args.study, split)
        info = json.loads((folder/'views.json').read_text())
        assert info['max_train'] == scale
        assert [str(c.filename) for c in held.capture_metadata] == info['withhold']
        assert [str(c.filename) for c in fit.capture_metadata] == info['fit']
        raw = [torch.tensor(np.load(args.study/'captures'/c.filename, mmap_mode='r')[
            TOP:TOP+SIZE, LEFT:LEFT+SIZE].astype('float32')) for c in fit.manifest.captures]
        _, img, kx, ky = preprocess_study_data(fit.manifest, raw, crop_offset=(TOP, LEFT))
        torch.testing.assert_close(img, fit.captures, rtol=0, atol=0)
        torch.testing.assert_close(kx, fit.illumination_kx, rtol=0, atol=0)
        torch.testing.assert_close(ky, fit.illumination_ky, rtol=0, atol=0)
        np.testing.assert_array_equal(np.load(folder/'held.npy'), held.captures.numpy())
        print(folder.name, 'identical training preprocessing, max =', scale)
        for record in sorted(folder.glob('*/fit.json')):
            mode = record.parent.name
            params = np.load(record.parent/'parameters.npz')
            assert np.isfinite(params['gains']).all() and np.all(params['gains']>0)
            offsets = params['offsets']
            assert offsets.shape == (109,) and np.isfinite(offsets).all() and np.all(offsets>=0)
            if mode == 'zero':
                assert np.all(offsets == 0)
            if mode == 'ring':
                assert len(set(offsets.tolist())) == 7
            obj = torch.from_numpy(np.load(record.parent/'object.npy')).to(torch.complex128)
            window = torch.from_numpy(params['pupil_window'])
            size = window.shape[0] // 2
            index = torch.arange(-size, size).roll(size)
            pupil = torch.zeros_like(obj)
            pupil[index[:,None], index[None,:]] = window.to(pupil.dtype)
            # Use different arithmetic from the fast training operator.
            # Check the first image in each of six noncentral rings.
            sample = [next(i for i,v in enumerate(info['withhold']) if v.startswith(f'imG-{r:02}'))
                      for r in range(1,7)]
            torch.set_default_dtype(torch.float64)
            expected = synthesize_captures(obj, pupil, held.illumination_kx[sample].double(),
                                           held.illumination_ky[sample].double(), SCALE).numpy()
            torch.set_default_dtype(torch.float32)
            pred = np.load(record.parent/'pred.npy', mmap_mode='r')[sample].astype(float)
            rel = np.linalg.norm(expected-pred, axis=(1,2))/np.linalg.norm(expected, axis=(1,2))
            print(' ', mode, 'relative L2 discrepancies', rel)
            assert rel.max() < 1e-4


if __name__ == '__main__':
    main()
