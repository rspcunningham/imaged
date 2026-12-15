"""Re-evaluate the no-ring-3 per-LED reconstructions at the saved final parameters."""
from pathlib import Path
import argparse
import csv
import json
import sys

import numpy as np
import torch
from imaged.core.forward import FPMForwardModel, SpectralWindow

HERE=Path(__file__).resolve().parent

@torch.no_grad()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study',type=Path)
    parser.add_argument('--experiment',type=Path,default=HERE.parent/'imaged-no-ring3')
    parser.add_argument('--cache',type=Path,required=True)
    args=parser.parse_args()
    args.cache.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(args.experiment))
    from fit import data, SIZE, SCALE
    splits=json.loads((args.experiment/'splits.json').read_text())['folds']
    records=[]
    checks=[]
    for split in splits:
        k=split['fold']
        root=args.experiment/'results'/f'fold{k}'
        folder=root/'learned'
        meta=json.loads((root/'views.json').read_text())
        train,held,scale=data(args.study,split)
        assert scale==meta['max_train']
        assert len(meta['fit'])==97 and len(meta['withhold'])==32
        assert all('03-' not in f for f in meta['fit']+meta['withhold'])
        for dataset in (train,held):
            assert all(str(c.filename)!='darkG-03.npy' for c in dataset.manifest.captures)
        np.testing.assert_array_equal(held.captures.numpy(),np.load(root/'held.npy'))
        params=np.load(folder/'parameters.npz')
        obj=torch.from_numpy(np.load(folder/'object.npy'))
        pupil=torch.from_numpy(params['pupil_window'])
        window=SpectralWindow(object_grid_size=SIZE*SCALE,capture_grid_size=SIZE,half_width=pupil.shape[-1]//2)

        def simulate(dataset,subset):
            assert [str(c.filename) for c in dataset.capture_metadata]==meta[subset]
            fw=FPMForwardModel(window,dataset.illumination_kx/SCALE,dataset.illumination_ky/SCALE)
            spectrum=fw.windowed_spectra(obj[None],slice(None))
            return fw.capture_intensity(spectrum*pupil[None,None])[0]
        bare=simulate(train,'fit')
        ref=simulate(held,'withhold').numpy()
        original=np.load(folder/'pred.npy')
        rel=np.linalg.norm((ref-original).astype(float),axis=(1,2))/np.linalg.norm(original.astype(float),axis=(1,2))
        assert rel.max()<1e-5
        gains=torch.from_numpy(params['gains'])
        offsets=torch.from_numpy(params['offsets'])
        predicted=bare*gains[:,None,None]+offsets[:,None,None]
        residual=torch.sqrt(predicted+.01)-torch.sqrt((train.captures+.01).clamp_min(0))
        per_image=residual.square().mean(dim=(1,2))
        assert torch.isfinite(per_image).all()
        np.save(args.cache/f'pred{k}.npy',bare.numpy())
        np.save(args.cache/f'y{k}.npy',train.captures.numpy())
        for i,name in enumerate(meta['fit']):
            records.append(dict(fold=k,filename=name,ring=int(name[4:6]),led=int(name[7:9]),
                                training_mse=float(per_image[i]),training_gain=float(gains[i]),
                                training_offset=float(offsets[i])))
        log=json.loads((folder/'fit.json').read_text())
        assert log['mode']=='learned' and log['epochs']==200
        check=dict(fold=k,logged_before_last_update=log['final_loss'],
                   recomputed_after_last_update=float(per_image.double().mean()),max_held_prediction_relative_error=float(rel.max()))
        checks.append(check)
        print(check,flush=True)
    for name,data_out in [('training_by_fold',records),('validation',checks)]:
        with (HERE/f'{name}.csv').open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=list(data_out[0]))
            w.writeheader()
            w.writerows(data_out)

if __name__=='__main__':
    main()
