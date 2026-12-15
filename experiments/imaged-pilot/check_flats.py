"""Compare two independent spatial regions within each July exposure.

Usage from the ImAGeD checkout
    uv run python /path/to/check_flats.py datasets/20260728-122052-usaf-g9

The regions follow figures/mtf_template.json. Read native green sites only.
Use matched dark frames, then correct for exposure. A common normalization
factor cancels from all correlations. No ImAGeD or torch imports are needed.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    parser.add_argument('--template', type=Path, default=Path('figures/mtf_template.json'))
    parser.add_argument('--output', type=Path, default=Path('results/july_background_pilot'))
    args = parser.parse_args()
    manifest = json.loads((args.study / 'info.json').read_text())
    assert manifest['study_id'] == '8aee1270-700c-48fd-aaef-add17b1d0158'
    assert manifest['bayer_format'] == 'BGGR'
    template = json.loads(args.template.read_text())
    locations = []
    for name in ['black', 'white']:
        rect = template['normalization_rois'][name]
        y, x = np.mgrid[rect['y0']:rect['y1'], rect['x0']:rect['x1']]
        green = (y + x) % 2 == 1
        locations.append((y[green], x[green]))

    def means(frame):
        assert frame['channel'] == 'G'
        image = np.load(args.study / 'captures' / frame['filename'], mmap_mode='r')
        assert image.shape == (1232, 1232)
        return np.array([image[indices].mean() for indices in locations])

    dark = {}
    illuminated = []
    for frame in manifest['captures']:
        if frame['led_positions']:
            illuminated.append(frame)
        else:
            dark.setdefault(frame['exposure'], []).append(means(frame))

    rows = []
    for frame in illuminated:
        exposure = frame['exposure']
        values = (means(frame) - np.mean(dark[exposure], axis=0)) / exposure
        rows.append((frame['filename'], int(frame['filename'].split('-')[1]), *values))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'flats.csv').open('w', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['filename', 'ring', 'black_counts_per_s', 'white_counts_per_s'])
        writer.writerows(rows)

    ring, black, white = np.array([r[1:] for r in rows]).T
    assert len(rows) == 145 and sum(map(len, dark.values())) == 7
    # Ring 3 is on the brightfield/darkfield boundary at the measured NA.
    centered = []
    for index in [4, 5, 6]:
        mask = ring == index
        values = np.stack([black[mask], white[mask]])
        centered.append(values - values.mean(axis=1, keepdims=True))
        print(f'Ring {index}, n={mask.sum()}, r={np.corrcoef(values)[0,1]:.4f}')
    residual = np.hstack(centered)
    print(f'Pooled after removing ring means, n={residual.shape[1]}, '
          f'r={np.corrcoef(residual)[0,1]:.4f}')


if __name__ == '__main__':
    main()
