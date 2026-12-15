"""Prepare the cleaned crop, with training-only scaling, from the original ImAGeD files."""
from dataclasses import replace
import numpy as np
import torch
from imaged import PtychStudy
from imaged.data.validate import validate_dataset
from imaged.data.types import is_illuminated_capture
from imaged.data.utils import prepare_captures
from imaged.data.bayer import demosaic

TOP, LEFT, SIZE, SCALE = 248, 400, 224, 4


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
