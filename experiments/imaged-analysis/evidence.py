"""Summaries of the localized target tests and two signed insertions."""
from pathlib import Path
import pandas as pd
import numpy as np
import json
from probe_summary import summary
ROOT=Path(__file__).resolve().parent
MODES=['zero','ring','learned']


def main():
    fits={f.stem for f in (ROOT/'probes').glob('*.json')} & {f.stem for f in (ROOT/'planted').glob('*.json')}
    folds=sorted({n.split('_')[0] for n in fits})
    complete=[f for f in folds if all(f+'_'+mode in fits for mode in MODES)]
    assert len(complete)>0
    data=[]
    checks=[]
    for f in complete:
        for mode in MODES:
            stem=f+'_'+mode
            for group in ['probes','planted']:
                base=ROOT/group/stem
                checks.append(json.loads(base.with_suffix('.json').read_text()))
                df=pd.read_csv(base.with_suffix('.csv'))
                n=9 if group=='probes' else 2
                assert len(df)==n*36*18
                assert np.isfinite(df[['before','after','delta','predicted_shift']]).all().all()
                assert np.allclose(df.after-df.before,df.delta,atol=1e-12,rtol=1e-8)
                df['contrast']=df.perturbation+'_'+df.amount
                data.append(df)
    z=pd.concat(data,ignore_index=True)
    boxes=['group','element','orientation']
    assert len(z.groupby(['fold','mode','view','contrast']+boxes))==len(z)
    box=summary(z,['mode','contrast']+boxes)
    box['bar_width_um']=500/(2**(box.group+(box.element-1)/6))
    box.to_csv(ROOT/'effects_by_box.csv',index=False)
    joint=summary(z,['mode','contrast'])
    joint=joint.merge(box.groupby(['mode','contrast']).delta_over_shift.count().rename('box_count'),
                     on=['mode','contrast'])
    joint=joint.merge(box.groupby(['mode','contrast']).mean_delta.apply(lambda v: (v>0).sum()).rename('boxes_worse'),
                     on=['mode','contrast'])
    joint.to_csv(ROOT/'effects.csv',index=False)
    summary(z,['mode','contrast','fold']).to_csv(ROOT/'effects_by_fold.csv',index=False)
    summary(z,['mode','contrast','group','element']).to_csv(ROOT/'effects_by_scale.csv',index=False)
    summary(z,['mode','contrast','led_ring']).to_csv(ROOT/'effects_by_ring.csv',index=False)
    bybox=box.pivot(index=['mode']+boxes,columns='contrast',values='mean_delta')
    bybox['both_signs_worse']=(bybox.injected_plus>0)&(bybox.injected_minus>0)
    print('Complete folds',complete,'Max relative RMS error', max(r['max_relative_rmse'] for r in checks))
    print(joint[joint.contrast.isin(['aligned_full','injected_plus','injected_minus','white_full','perpendicular_full'])][
            ['mode','contrast','percent_change','boxes_worse','box_count']].round(3))
    print('Both insertion signs worse', bybox.groupby('mode').both_signs_worse.sum())
    print('Rows with target attenuation helping')
    print(bybox.loc[bybox.aligned_full<=0,['aligned_full','aligned_half']])
    print('Largest absolute differences from the full perturbed FFT',
          max(r['direct_check'] for r in checks))
    assert all(r['support_pixels']==20997 for r in checks)

if __name__=='__main__':
    main()
