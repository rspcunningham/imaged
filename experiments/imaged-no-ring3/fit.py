"""Fit ImAGeD on the 97 training LEDs and save predictions for 32 withheld views.
Run with ImAGeD commit 683f0ef and Python 3.13.
"""
from dataclasses import replace
from imaged.data.validate import validate_dataset
from imaged.data.types import is_illuminated_capture
from imaged.data.utils import prepare_captures
from imaged.data.bayer import demosaic
from imaged.core.forward import FPMForwardModel
from imaged.core.model import PtychographyModel
from contextlib import nullcontext
from pathlib import Path
import argparse
import json
from unittest.mock import patch

import numpy as np
import torch
from imaged import PtychStudy, SolverLearningRates, solve_study
from imaged.core.nuisance import Backgrounds

TOP, LEFT, SIZE, SCALE = 248, 400, 224, 4
WHITE = (504, 410, 549, 456)  # July template, most distant corners are in the crop
MODES = ['zero', 'learned', 'frozen', 'ring']


def rectangle(bounds, scale=1):
    x0, y0, x1, y1 = bounds
    return np.s_[(y0-TOP)*scale:(y1-TOP)*scale, (x0-LEFT)*scale:(x1-LEFT)*scale]


def ring_backgrounds(study):
    """Tie offsets by LED ring, giving the central LED its own offset."""
    ring = torch.tensor([int(Path(c.filename).name.split('-')[1]) for c in study.capture_metadata])
    assert ring.bincount().tolist() == [1, 6, 9, 0, 18, 27, 36]
    # Compress the physical labels [0, 1, 2, 4, 5, 6] to six active parameters.
    labels, ring = torch.unique(ring, sorted=True, return_inverse=True)
    assert labels.tolist() == [0, 1, 2, 4, 5, 6]

    class RingBackgrounds(torch.nn.Module):
        def __init__(self, measured):
            super().__init__()
            init = Backgrounds(measured).incoherent_intensity().detach()
            means = torch.stack([init[ring == i].mean() for i in range(len(labels))])
            self.logits = torch.nn.Parameter(torch.log(torch.expm1(means)))
            self.register_buffer('index', ring)

        def incoherent_intensity(self):
            return torch.nn.functional.softplus(self.logits)[self.index]

    return RingBackgrounds


def data(path, split):
    m = validate_dataset(path).manifest
    assert str(m.study_id) == '8aee1270-700c-48fd-aaef-add17b1d0158'
    assert m.bayer_format == 'BGGR' and TOP % 2 == 0 and LEFT % 2 == 0
    assert all(c.channel == 'G' for c in m.captures)
    # The 12 ms dark reference is shared across the innermost rings.
    # Remove the one from the excluded acquisition block before averaging.
    removed = {str(c.filename) for c in m.captures
               if str(c.filename).startswith('imG-03-') or str(c.filename)=='darkG-03.npy'}
    assert len(removed)==17 and 'darkG-03.npy' in removed
    m = replace(m, captures=[c for c in m.captures if str(c.filename) not in removed])
    assert len(m.captures)==135
    lit = {str(c.filename) for c in m.captures if is_illuminated_capture(c)}
    train, test = set(split['fit']), set(split['withhold'])
    assert train.isdisjoint(test) and train | test == lit
    assert len(train) == 97 and len(test) == 32

    def subset(names, scale=None):
        manifest = replace(m, captures=[c for c in m.captures if
                                      not is_illuminated_capture(c) or str(c.filename) in names])
        caps, _, kx, ky = prepare_captures(manifest)
        raw = np.stack([np.load(path / 'captures' / c.filename, mmap_mode='r')[
            TOP:TOP+SIZE, LEFT:LEFT+SIZE] for c in manifest.captures]).astype(np.float32)
        green = demosaic(torch.from_numpy(raw), pattern=m.bayer_format)[:,1]
        dark = {}
        images = {}
        for i, c in enumerate(manifest.captures):
            if is_illuminated_capture(c):
                images[c.filename] = green[i]
            else:
                dark.setdefault(c.exposure, []).append(green[i])
        mean_dark = {k: torch.stack(v).mean(0) for k, v in dark.items()}
        intensities = torch.stack([(images[c.filename] - mean_dark[c.exposure]) / c.exposure
                                   for c in caps])
        if scale is None:
            scale = intensities.max().item()
        assert scale > 0 and torch.isfinite(intensities).all()
        return PtychStudy(manifest, caps, intensities/scale, kx, ky), scale

    fit, scale = subset(train)
    held, _ = subset(test, scale)
    assert str(fit.capture_metadata[0].filename) == 'imG-00-00.npy'
    return fit, held, scale


def solve(study, held, mode, args, out):
    setup = nullcontext()
    if mode == 'zero':
        setup = patch.object(Backgrounds, 'incoherent_intensity',
                             lambda self: torch.zeros_like(self.raw_backgrounds))
    elif mode == 'ring':
        setup = patch('imaged.core.model.Backgrounds', ring_backgrounds(study))

    models = []
    def factory(*a, **kw):
        model = PtychographyModel(*a, **kw)
        models.append(model)
        return model

    with setup, patch('imaged.core.solver.PtychographyModel', factory):
        result = solve_study(study, patch_size=SIZE, object_to_capture_ratio=SCALE,
                             pupil_phase_radial_order=3, pupil_amplitude_radial_order=0,
                             epochs=args.epochs, device='cpu', patch_batch_size=1,
                             illumination_chunk_size=97, loss_epsilon=0.01,
                             learning_rates=SolverLearningRates(
                                 object=0.1, pupil=0.01, illumination_gains=0.1,
                                 backgrounds=0.1 if mode in ('learned', 'ring') else 0.0))
        model, = models
        with torch.no_grad():
            fw = FPMForwardModel(model.window, held.illumination_kx/SCALE, held.illumination_ky/SCALE)
            spectra = fw.windowed_spectra(result.object[None], slice(None))
            predicted = fw.capture_intensity(model.pupil()[:,None] * spectra)[0]
            assert predicted.shape == held.captures.shape and torch.isfinite(predicted).all()
            np.save(out / 'pred.npy', predicted.numpy())
            np.savez(out / 'parameters.npz',
                     gains=model.illumination_gains().numpy(),
                     offsets=model.backgrounds.incoherent_intensity().numpy(),
                     pupil_window=model.pupil().numpy()[0],
                     cutoff=model.pupil.pupil_cutoff_cyc_per_px.numpy())
    obj = result.object.numpy()
    np.save(out / 'object.npy', obj)
    summary = result.metrics[0]['metrics']['summary']
    white = np.abs(obj[rectangle(WHITE, SCALE)].astype(np.complex128))**2
    record = dict(mode=mode, epochs=args.epochs, white_mean=float(white.mean()),
                  white_cv=float(white.std()/white.mean()), **summary)
    (out / 'fit.json').write_text(json.dumps(record, indent=2)+'\n')
    print(record, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument('study', type=Path)
    parser.add_argument('--output', type=Path, default=here/'results')
    parser.add_argument('--folds', type=int, nargs='+', default=range(4))
    parser.add_argument('--modes', choices=MODES, nargs='+', default=['zero','ring','learned'])
    parser.add_argument('--epochs', type=int, default=200)
    args = parser.parse_args()
    splits = json.loads((here/'splits.json').read_text())
    for fold in args.folds:
        split = splits['folds'][fold]
        assert split['fold'] == fold
        study, held, scale = data(args.study, split)
        folder = args.output/f'fold{fold}'
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder/'held.npy', held.captures.numpy())
        info = dict(fold=fold, max_train=scale, fit=[str(c.filename) for c in study.capture_metadata],
                    withhold=[str(c.filename) for c in held.capture_metadata])
        (folder/'views.json').write_text(json.dumps(info, indent=2)+'\n')
        for mode in args.modes:
            out = folder/mode
            out.mkdir(exist_ok=True)
            if (out/'fit.json').exists():
                assert json.loads((out/'fit.json').read_text())['epochs'] == args.epochs
                continue
            print('Fitting', fold, mode, flush=True)
            solve(study, held, mode, args, out)


if __name__ == '__main__':
    main()
