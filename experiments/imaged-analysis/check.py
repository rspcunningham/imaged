"""Check the full tabular results independently of the archived model arrays."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "imaged-heldout"))
from score import mask_codes

ROOT=Path(__file__).resolve().parent
RES=ROOT.parent/'imaged-heldout'/'results'
models=['zero','ring','learned']
meta=json.loads((ROOT/'inputs/info.json').read_text())
illuminated={c['filename'] for c in meta['captures'] if c['led_positions']}
assert len(illuminated)==145
codes=mask_codes()
assert np.sum(codes==-1)==224*224-30976
used=[]
phases=[]
for fold in range(4):
    folder=RES/f'fold{fold}'
    manifest=json.loads((folder/'views.json').read_text())
    fit,hold=manifest['fit'],manifest['withhold']
    assert len(fit)==109 and len(hold)==36
    assert set(fit).isdisjoint(hold) and set(fit+hold)==illuminated
    assert 'imG-00-00.npy' in fit
    used.extend(hold)
    for model in models:
        stats=json.loads((folder/model/'fit.json').read_text())
        assert stats['epochs']==200 and stats['losses_finite']
        scores=pd.read_csv(folder/model/'phases.csv')
        assert len(scores)==36*4*2 and set(scores.filename)==set(hold)
        assert set(scores.calibration)=={'affine','gain'}
        assert set(scores.phase)=={0,1,2,3} and not scores.duplicated(['phase','filename','calibration']).any()
        assert scores[['gain','offset']].ge(0).all().all()
        assert (scores.loc[scores.calibration=='gain','offset']==0).all()
        phases.append(scores)
assert len(set(used))==len(used)==144
views=pd.read_csv(ROOT/'paired_views.csv').set_index(['filename','mode']).sort_index()
assert len(views)==432
phases=pd.concat(phases,ignore_index=True)
for cal,col in [('affine','amplitude_mse'),('gain','gain_only_mse')]:
    phase=phases[phases.calibration==cal].groupby(['filename','mode']).amplitude_mse.mean().sort_index()
    assert phase.index.equals(views.index)
    np.testing.assert_allclose(phase,views[col],rtol=1e-9,atol=1e-14)
summary=pd.read_csv(RES/'summary.csv')
check=pd.read_csv(ROOT/'models.csv').set_index('mode')
for col in ['amplitude_mse','relative_mse','flat_mse']:
    pooled=summary.query("fold=='pooled' and calibration=='affine' and group=='equal_led'").set_index('mode')
    assert (pooled.views==144).all()
    np.testing.assert_allclose(pooled.loc[models,col],check.loc[models,col],rtol=1e-9)
effects=pd.read_csv(ROOT/'effects.csv')
assert len(effects)==3*11 and set(effects.n)=={18*144}
assert (effects.box_count==18).all()
replay=pd.read_csv(ROOT/'replay.csv')
assert len(replay)==18 and (replay.tests==72).all()
trials=pd.read_csv(ROOT/'replay_trials.csv')
assert len(trials)==18*72
for q in ['aligned_full','injected_plus','injected_minus']:
    lhs=replay[(replay.contrast==q)&(replay.policy=='all')].mean_delta.item()
    rhs=effects[(effects.contrast==q)&(effects['mode']=='ring')].mean_delta.item()
    assert np.isclose(lhs,rhs,atol=1e-12)
sel=pd.read_csv(ROOT/'acquisition_choices.csv')
assert len(sel)==4*36*18*3
assert sel.specific.sum()==sel.shared.sum()==1296
print('Passed. 12 fits, 144 distinct held-out LEDs, 3,456 calibrations, 85,536 paired local edits, 216 acquisition questions.')
