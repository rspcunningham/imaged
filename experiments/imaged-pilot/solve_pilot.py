"""Small, single-patch pilot on the 28 July study. Run from the ImAGeD checkout.

    uv run python /path/to/solve_pilot.py datasets/20260728-122052-usaf-g9

Uses the public ImAGeD solver at commit 683f0ef. Only the background changes.
Saves full complex arrays, so a different score needs no further reconstruction.
"""
from contextlib import nullcontext
from pathlib import Path
import argparse
import json
from unittest.mock import patch

import numpy as np
import torch
from imaged import ImageCrop, PtychStudy, SolverLearningRates, solve_study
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
    assert ring.bincount().tolist() == [1, 8, 12, 16, 24, 36, 48]

    class RingBackgrounds(torch.nn.Module):
        def __init__(self, measured):
            super().__init__()
            init = Backgrounds(measured).incoherent_intensity().detach()
            means = torch.stack([init[ring == i].mean() for i in range(7)])
            self.logits = torch.nn.Parameter(torch.log(torch.expm1(means)))
            self.register_buffer('index', ring)

        def incoherent_intensity(self):
            return torch.nn.functional.softplus(self.logits)[self.index]

    return RingBackgrounds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    parser.add_argument('--output', type=Path, default=Path('results/july_background_pilot'))
    parser.add_argument('--modes', choices=MODES, nargs='+', default=MODES)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    study = PtychStudy.load(args.study, crop=ImageCrop(top=TOP, left=LEFT, width=SIZE, height=SIZE))
    assert str(study.manifest.study_id) == '8aee1270-700c-48fd-aaef-add17b1d0158'
    for mode in args.modes:
        setup = nullcontext()
        if mode == 'zero':
            setup = patch.object(Backgrounds, 'incoherent_intensity',
                                 lambda self: torch.zeros_like(self.raw_backgrounds))
        elif mode == 'ring':
            setup = patch('imaged.core.model.Backgrounds', ring_backgrounds(study))
        with setup:
            result = solve_study(study, patch_size=SIZE, object_to_capture_ratio=SCALE,
                                 pupil_phase_radial_order=3, pupil_amplitude_radial_order=0,
                                 epochs=args.epochs, device=args.device, patch_batch_size=1,
                                 illumination_chunk_size=145, loss_epsilon=0.01,
                                 learning_rates=SolverLearningRates(
                                     object=0.1, pupil=0.01, illumination_gains=0.1,
                                     backgrounds=0.1 if mode in ('learned', 'ring') else 0.0))
        obj = result.object.numpy()
        np.save(args.output / f'{mode}.npy', obj)
        metrics = result.metrics[0]['metrics']['summary']
        white = np.abs(obj[rectangle(WHITE, SCALE)].astype(np.complex128))**2
        record = dict(mode=mode, epochs=args.epochs, device=args.device,
                      white_mean=float(white.mean()), white_cv=float(white.std()/white.mean()),
                      **metrics)
        (args.output / f'{mode}.json').write_text(json.dumps(record, indent=2)+'\n')
        print(record, flush=True)


if __name__ == '__main__':
    main()
