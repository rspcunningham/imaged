"""Verify splits, loss aggregation and the simulation checks. With arrays, check every query MSE."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from score import mask_codes

HERE = Path(__file__).resolve().parent
RES = HERE/'results'
MODES = ['zero','ring','learned']
RINGS = [1,2,4,5,6]


def check_errors(folder, measurements, views, phases, masks):
    raw = np.load(folder/'pred.npy',mmap_mode='r')
    assert raw.shape==measurements.shape==(32,224,224)
    assert np.isfinite(raw).all() and raw.min() >= -1e-5
    by_name = phases.set_index(['filename','calibration','phase'])
    for i,name in enumerate(views):
        p = np.maximum(raw[i].astype(float),0)
        y = measurements[i].astype(float)
        for phase in range(4):
            query=(masks>=0)&(masks!=phase)
            target=np.sqrt(np.maximum(y[query]+.01,0))
            for cal in ['affine','gain']:
                row=by_name.loc[(name,cal,phase)]
                proposed=np.sqrt(row.gain*p[query]+row.offset+.01)
                assert abs(np.mean((proposed-target)**2)-row.amplitude_mse)<1e-12


def main():
    masks=mask_codes()
    np.testing.assert_array_equal(masks,np.load(RES/'mask_codes.npy'))
    assert np.bincount((masks+1).ravel()).tolist()==[19200]+[7744]*4
    with_arrays=(RES/'fold0'/'held.npy').exists()
    splits=json.loads((HERE/'splits.json').read_text())['folds']
    inventory=json.loads((HERE/'local/inputs/info.json').read_text())['captures']
    lights={v['filename'] for v in inventory if v['led_positions']}
    assert len(lights)==129 and len(inventory)==135
    assert not any(v['filename'].startswith('imG-03-') or v['filename']=='darkG-03.npy' for v in inventory)
    all_held=[]
    cases=[]
    simulations=[]
    for k,split in enumerate(splits):
        f=RES/f'fold{k}'
        info=json.loads((f/'views.json').read_text())
        assert info['fold']==split['fold']==k
        train,held=info['fit'],info['withhold']
        assert train==split['fit'] and held==split['withhold']
        assert set(train).isdisjoint(held) and set(train+held)==lights
        assert len(train)==97 and len(held)==32
        assert 'imG-00-00.npy' in train
        assert all(int(n[-6:-4])%4==k for n in held)
        all_held.extend(held)
        sim=pd.read_csv(f/'simulation_check.csv')
        assert len(sim)==96 and set(sim.filename)==set(held)
        assert set(sim['mode'])==set(MODES) and (sim.fold==k).all()
        assert not sim.duplicated(['mode','filename']).any() and sim.relative_l2.max()<1e-4
        simulations.append(sim)
        if with_arrays:
            measurements=np.load(f/'held.npy',mmap_mode='r')
            assert np.isfinite(measurements).all()
        for mode in MODES:
            folder=f/mode
            record=json.loads((folder/'fit.json').read_text())
            assert record['mode']==mode and record['epochs']==200 and record['losses_finite']
            phase=pd.read_csv(folder/'phases.csv')
            assert set(phase.filename)==set(held) and len(phase)==32*4*2
            assert (phase.fold==k).all() and (phase['mode']==mode).all()
            assert set(phase.phase)==set(range(4)) and set(phase.calibration)=={'affine','gain'}
            assert not phase.duplicated(['filename','phase','calibration']).any()
            assert phase[['gain','offset']].ge(0).all().all()
            assert (phase[phase.calibration=='gain'].offset==0).all()
            if with_arrays:
                check_errors(folder, measurements, held, phase, masks)
            cases.append(phase)
    assert len(set(all_held))==len(all_held)==128
    phases=pd.concat(cases,ignore_index=True)
    index=['fold','mode','filename','calibration']
    metrics=['amplitude_mse','intensity_mse','flat_mse']
    means=phases.groupby(index)[metrics].mean().sort_index()
    view=pd.read_csv(RES/'views.csv').set_index(index).sort_index()
    assert view.index.equals(means.index)
    np.testing.assert_allclose(view[metrics],means,rtol=1e-9,atol=1e-14)
    np.testing.assert_allclose(view.relative_mse,view.amplitude_mse/view.flat_mse,rtol=1e-8)
    paired=pd.read_csv(HERE/'paired_views.csv').sort_values(['fold','mode','filename'])
    assert len(paired)==384 and set(paired.ring)==set(RINGS)
    assert set(paired.filename)==set(all_held)
    for calibration,column in [('affine','amplitude_mse'),('gain','gain_only_mse')]:
        values=means.xs(calibration,level='calibration')
        assert values.index.equals(paired.set_index(index[:3]).index)
        np.testing.assert_allclose(values.amplitude_mse,paired[column],rtol=1e-9,atol=1e-14)
    summary=pd.read_csv(RES/'summary.csv')
    assert len(summary)==3*2*5*7
    assert set(summary.group)=={'equal_led','equal_ring',*[f'ring{i}' for i in RINGS]}
    assert np.isfinite(summary[metrics+['relative_mse']]).all().all()
    pool=summary.query("fold=='pooled' and calibration=='affine' and group=='equal_led'").set_index('mode')
    models=pd.read_csv(HERE/'models.csv').set_index('mode')
    alt=pd.read_csv(HERE/'comparison'/'procedures.csv')
    assert (alt.n==128).all() and len(alt)==6
    assert (pool.views==128).all()
    for metric in ['amplitude_mse','flat_mse','relative_mse']:
        ref=paired.groupby('mode')[metric].mean().loc[MODES]
        np.testing.assert_allclose(pool.loc[MODES,metric],ref,rtol=1e-9)
        np.testing.assert_allclose(models.loc[MODES,metric],ref,rtol=1e-9)
    results=pd.concat(simulations,ignore_index=True)
    print(f'{len(cases)} fits, {len(set(all_held))} distinct withheld views, {len(phases)} calibrations. All tabular checks passed.')
    print(f'Maximum relative L2 error for {len(results)} full-grid predictions: {results.relative_l2.max():.3g}.')
    if with_arrays:
        print('Recomputed every query amplitude error from predictions and measurements.')


if __name__=='__main__':
    main()
