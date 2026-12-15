"""Geometric redundancy of design subsets. No reconstructions fit here."""
import json
import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def coverage(m, size=1601):
    captures = [c for c in m['captures'] if c['led_positions']]
    positions = np.array([[c['led_positions'][0][k] for k in 'xyz'] for c in captures])
    xy = positions[:,:2] / np.linalg.norm(positions, axis=1, keepdims=True)
    ring = np.array([int(c['filename'].split('-')[1]) for c in captures])
    n = np.array([int(c['filename'][-6:-4]) for c in captures])
    # Include the central LED for every subset.
    exposure = np.array([c['exposure'] for c in captures])
    na = m['numerical_aperture']
    subsets = {'all':ring>=0, 'inner_four':ring<=3}
    for stride in [2,4]:
        for phase in range(stride):
            subsets[f'stride_{stride}_phase_{phase}'] = (ring==0)|(n%stride==phase)
    x = np.linspace(-.5,.5,size)
    masks = {name:np.zeros((size,size),np.uint8) for name in subsets}
    assert np.max(np.abs(xy)) + na < .5
    for j,(cx,cy) in enumerate(xy):
        a,b = np.searchsorted(x,[cx-na,cx+na])
        p,q = np.searchsorted(x,[cy-na,cy+na])
        grid = (x[None,a:b]-cx)**2+(x[p:q,None]-cy)**2<=na**2
        for name,subset in subsets.items():
            if subset[j]:
                masks[name][p:q,a:b] += grid
    total = (masks['all']>0).sum()
    rows=[]
    for name,subset in subsets.items():
        z=masks[name]
        rows.append(dict(name=name, leds=int(subset.sum()), exposure_s=exposure[subset].sum(),
                         area_once=(z>=1).sum()/total, area_twice=(z>=2).sum()/total,
                         area_four_times=(z>=4).sum()/total))
    return rows


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    args = parser.parse_args()
    rows = coverage(json.loads(args.manifest.read_text()))
    with (ROOT/'coverage.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
