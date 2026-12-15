"""Evaluate the frozen view choices against unseen measurements.

Compare one LED per ring to the exact expectation across all random choices.
"""
import json
import pandas as pd
import numpy as np
from design import ROOT, KEYS


def main():
    forecast=pd.read_csv(ROOT/'acquisition_choices.csv')
    # Two additional reference policies computed before loading any query measurements.
    caps={c['filename']:c for c in json.loads((ROOT/'inputs/info.json').read_text())['captures']}
    def alignment(row):
        p=caps[row.view]['led_positions'][0]
        return abs(p[row.orientation.lower()])/np.hypot(p['x'],p['y'])
    forecast['cosine']=[alignment(r) for r in forecast.itertuples()]
    forecast['axis']=np.isclose(forecast.cosine,forecast.groupby(KEYS+['led_ring']).cosine.transform('max'),atol=1e-9,rtol=1e-9)
    # Mean predicted discriminability across the other eight patches of the same orientation.
    others=forecast.groupby(['fold','contrast','orientation','view']).forecast.transform('sum')-forecast.forecast
    forecast['others']=others
    forecast['orientation_only']=forecast.groupby(KEYS+['led_ring']).others.rank('first',ascending=False)==1
    observations=[]
    for n in forecast.fold.unique():
        for group in ['probes','planted']:
            frame=pd.read_csv(ROOT/group/f'fold{n}_ring.csv')
            frame['contrast']=frame.perturbation+'_'+frame.amount
            observations.append(frame)
    observed=pd.concat(observations,ignore_index=True)
    df=forecast.merge(observed[KEYS+['view','delta','before','predicted_shift']],on=KEYS+['view'],validate='one_to_one')
    assert len(df)==len(forecast)
    rows=[]
    for key,g in df.groupby(KEYS):
        original=g
        labels=dict(zip(KEYS,key))
        assert len(g)==36
        for policy in ['specific','shared','random','axis','orientation_only','all']:
            if policy in ('axis','random'):
                if policy=='axis':
                    g=g[g.axis]
                    assert len(g.led_ring.unique())==6
                # Exact distribution across one uniform random LED from each ring.
                values=np.array([0.])
                for _,ring in g.groupby('led_ring'):
                    values=(values[:,None]+ring.delta.to_numpy()[None,:]).ravel()
                if policy=='random':assert len(values)==2*3*4*6*9*12
                cost,nviews=.15,6
                aver=g.groupby('led_ring').mean(numeric_only=True).mean()
                margin=values/nviews
                g=original
            else:
                h=g if policy=='all' else g[g[policy]]
                cost,nviews=h.exposure.sum(),len(h)
                aver=h.mean(numeric_only=True)
                margin=np.array([aver['delta']])
            assert np.isclose(aver['delta'],margin.mean())
            rows.append(dict(**labels,policy=policy,exposure_s=cost,views=nviews,
                original_wins=np.mean(margin>0),original_error=aver['before'],mean_delta=margin.mean(),
                predicted_shift=aver['predicted_shift'],forecast=aver['forecast']))
    trial=pd.DataFrame(rows)
    trial.to_csv(ROOT/'replay_trials.csv',index=False)
    for keys,name in [(['contrast','policy'],'replay'),(['contrast','policy','fold'],'replay_by_fold'),
                      (['contrast','policy','group','element'],'replay_by_scale')]:
        scores=trial.groupby(keys,as_index=False).agg(tests=('mean_delta','size'),
                original_wins=('original_wins','mean'), mean_delta=('mean_delta','mean'),
                original_error=('original_error','mean'), views=('views','mean'), exposure_s=('exposure_s','mean'))
        scores['percent_change']=scores.mean_delta/scores.original_error*100
        scores.to_csv(ROOT/(name+'.csv'),index=False)
        if name=='replay':print(scores.round(7).to_string(index=False))


if __name__=='__main__':
    main()
