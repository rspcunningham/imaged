"""Nominal pupil support remaining in each split, using the retained geometry only."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent


def main():
    info=json.loads((ROOT/'local/inputs/info.json').read_text())
    splits=json.loads((ROOT/'splits.json').read_text())['folds']
    names={c['filename']:c for c in info['captures'] if c['led_positions']}
    assert len(names)==129 and not any(k.startswith('imG-03-') for k in names)
    na=info['numerical_aperture']
    groups={'all_retained':set(names)}
    for split in splits:
        groups['fold'+str(split['fold'])]=set(split['fit'])
    grid=np.linspace(-.5,.5,3201)
    counts={k:np.zeros((len(grid),len(grid)),np.uint8) for k in groups}
    for name,cap in names.items():
        pos=np.array([cap['led_positions'][0][a] for a in 'xyz'])
        x,y=(pos/np.linalg.norm(pos))[:2]
        i,j=grid.searchsorted([x-na,x+na])
        k,l=grid.searchsorted([y-na,y+na])
        disk=(grid[None,i:j]-x)**2 + (grid[k:l,None]-y)**2 <= na**2
        for key,leds in groups.items():
            if name in leds:
                counts[key][k:l,i:j]+=disk
    full=(counts['all_retained']>0).sum()
    rows=[]
    for key,z in counts.items():
        rows.append(dict(split=key,illuminations=len(groups[key]),area_fraction=(z>0).sum()/full,
                         covered_twice=(z>=2).sum()/full,covered_four_times=(z>=4).sum()/full))
    with (ROOT/'coverage.csv').open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    main()
