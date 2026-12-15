"""Verify that local tests use the same views and all replay choices are admissible."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
labels={'zero','ring','learned'}
folds=json.loads((ROOT.parent/'splits.json').read_text())['folds']
counts=[]
for kind,changes in [('probes',9),('planted',2)]:
    for fold in folds:
        k=fold['fold']
        for mode in labels:
            src=ROOT/kind/f'fold{k}_{mode}'
            logs=json.loads(src.with_suffix('.json').read_text())
            rows=pd.read_csv(src.with_suffix('.csv'))
            assert (rows.fold==k).all() and (rows['mode']==mode).all()
            assert set(rows.view)==set(fold['withhold']) and set(rows.led_ring)=={1,2,4,5,6}
            assert len(rows)==32*18*changes
            assert logs['views']==32 and logs['support_pixels']==20997
            assert logs['max_relative_rmse']<1e-4 and logs['direct_check']<1e-9
            counts.append(len(rows))
policies=pd.read_csv(ROOT/'acquisition_choices.csv')
keys=['fold','contrast','group','element','orientation']
assert len(policies)==4*32*18*3
for fold in folds:
    subset=policies[policies.fold==fold['fold']]
    assert set(subset.view)==set(fold['withhold'])
for policy in ['specific','shared']:
    selected=policies[policies[policy]]
    assert (selected.groupby(keys).size()==5).all()
    assert np.allclose(selected.groupby(keys).exposure.sum(),.138)
    assert not selected.duplicated(keys+['led_ring']).any()
replay=pd.read_csv(ROOT/'replay.csv')
assert len(replay)==18 and (replay.tests==72).all()
assert np.allclose(replay[replay.policy=='all'].exposure_s,1.194)
assert np.allclose(replay[replay.policy!='all'].exposure_s,.138)
summary=pd.read_csv(ROOT/'effects.csv')
assert len(summary)==33 and (summary.n==128*18).all() and (summary.box_count==18).all()
for x in ('aligned_full','injected_plus','injected_minus'):
    a=summary.loc[(summary['mode']=='ring') & (summary.contrast==x),'mean_delta'].item()
    b=replay.loc[(replay.policy=='all') & (replay.contrast==x),'mean_delta'].item()
    assert np.isclose(a,b,atol=1e-12)
print(f'All {sum(counts):,} local interventions and 216 view selection questions match the retained folds.')
