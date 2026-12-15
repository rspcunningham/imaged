"""Summarize saved July pilot objects. Uses only NumPy and the ImAGeD template.

These are descriptive diagnostic scores. The bar score is a fixed-frequency
sinusoidal regression, not the image-eval square-wave MTF or a resolution cutoff.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

TOP, LEFT, SIZE, SCALE = 248, 400, 224, 4
PIXEL_MM = 1.12e-3 / (2.7 * SCALE)


def region(image, rect):
    y0, y1 = (rect['y0'] - TOP) * SCALE, (rect['y1'] - TOP) * SCALE
    x0, x1 = (rect['x0'] - LEFT) * SCALE, (rect['x1'] - LEFT) * SCALE
    assert 0 <= y0 < y1 <= image.shape[0] and 0 <= x0 < x1 <= image.shape[1]
    return image[y0:y1, x0:x1]


def bar_score(image, roi):
    """Fit intercept + sin + cos over the central 60% of the length of each bar."""
    patch = region(image, roi['rect'])
    if roi['orientation'] == 'Y':
        patch = patch.T
    trim = int(round(0.2 * patch.shape[0]))
    profile = patch[trim:-trim].mean(axis=0)
    frequency = 2 ** (roi['group'] + (roi['element'] - 1) / 6)
    phase = np.arange(len(profile)) * (2 * np.pi * PIXEL_MM * frequency)
    x = np.column_stack([np.ones_like(phase), np.cos(phase), np.sin(phase)])
    _, a, b = np.linalg.lstsq(x, profile, rcond=None)[0]
    return float(np.hypot(a, b))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--template', type=Path, default=Path('figures/mtf_template.json'))
    parser.add_argument('--input', type=Path, default=Path('results/july_background_pilot'))
    args = parser.parse_args()
    template = json.loads(args.template.read_text())
    scores = []
    for path in sorted(args.input.glob('*.npy')):
        obj = np.load(path)
        assert obj.shape == (SIZE * SCALE,) * 2 and np.iscomplexobj(obj)
        image = np.abs(obj.astype(np.complex128)) ** 2
        white = region(image, template['normalization_rois']['white'])
        record = json.loads(path.with_suffix('.json').read_text())
        assert np.isclose(white.std() / white.mean(), record['white_cv'])
        row = dict(mode=path.stem, white_cv=record['white_cv'], final_loss=record['final_loss'])
        for group in [8, 9]:
            results = {}
            for roi in template['bar_rois']:
                if roi['group'] == group:
                    name = f"g{group}e{roi['element']}{roi['orientation']}"
                    results[name] = bar_score(image / white.mean(), roi)
            row[f'g{group}_median'] = float(np.median(list(results.values())))
            row.update(results)
        scores.append(row)
        print(path.stem, *(f'{k}={v:.6g}' for k, v in row.items() if k != 'mode'))
    if not scores:
        raise SystemExit('No pilot arrays found')
    with (args.input / 'scores.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)


if __name__ == '__main__':
    main()
