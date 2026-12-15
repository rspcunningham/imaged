"""Summarize all probes. Each ROI-by-view gets equal weight."""
from pathlib import Path
import pandas as pd
import numpy as np
import json

ROOT=Path(__file__).resolve().parent


def summary(dataset, keys):
    x=dataset.groupby(keys,as_index=False).agg(n=('delta','size'), before=('before','mean'),
                                              after=('after','mean'), shift=('predicted_shift','mean'),
                                              mean_delta=('delta','mean'), increased=('delta',lambda v:(v>0).sum()))
    x['percent_change'] = 100*x.mean_delta/x.before
    x['delta_over_shift'] = x.mean_delta/x['shift']
    return x


def main():
    paths=sorted((ROOT/'probes').glob('*.json'))
    reports=[json.loads(p.read_text()) for p in paths]
    df=pd.concat([pd.read_csv(p.with_suffix('.csv')) for p in paths],ignore_index=True)
    assert all(len(g)==32*18*9 for _,g in df.groupby(['fold','mode']))
    assert np.isfinite(df[['before','after','delta','predicted_shift']]).all().all()
    assert np.allclose(df.after-df.before,df.delta,atol=1e-12,rtol=1e-8)
    keys=['mode','amount','perturbation']
    group=summary(df,keys)
    group.to_csv(ROOT/'probe_models.csv',index=False)
    summary(df,keys+['fold']).to_csv(ROOT/'probe_folds.csv',index=False)
    summary(df,keys+['group','element']).to_csv(ROOT/'probe_elements.csv',index=False)
    summary(df,keys+['group','element','orientation']).to_csv(ROOT/'probe_boxes.csv',index=False)
    summary(df,keys+['led_ring']).to_csv(ROOT/'probe_rings.csv',index=False)
    print('Number of fits',len(reports),'max relative RMSE',max(r['max_relative_rmse'] for r in reports))
    print(group.loc[group.amount=='full',['mode','perturbation','percent_change','delta_over_shift']].round(4))
    # The group/element numbers are USAF 1951 specifications.
    filt=df[(df.perturbation=='aligned')&(df.amount=='full')]
    print(summary(filt,['group','element','mode']).pivot(index=['group','element'],columns='mode',values='percent_change').round(2))
    print(summary(filt,['fold','mode']).pivot(index='fold',columns='mode',values='percent_change').round(2))


if __name__ == '__main__':
    main()
