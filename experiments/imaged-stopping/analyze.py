"""Build learning curves and evaluate validation-only choices on disjoint images."""
from pathlib import Path
import json
import argparse
import csv

import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent
RINGS=[1,2,4,5,6]
def collect(root,out,folds):
    diagnostics=[]; scores=[]; objectives=[]
    for k in folds:
        path=root/f'fold{k}'
        meta=json.loads((path/'meta.json').read_text())
        assert len(meta['steps'])==53 and meta['fold']==k and meta['steps'][-1]==1000
        assert set(meta['fit']).isdisjoint(meta['withhold'])
        assert len(meta['fit'])==97 and len(meta['withhold'])==32
        assert not any(n.startswith('imG-03-') for n in meta['fit']+meta['withhold'])
        (out/f'fold{k}.json').write_text(json.dumps(meta,indent=2)+'\n')
        obj=pd.read_csv(path/'objective.csv').drop_duplicates(subset=['step'],keep='last').sort_values('step')
        obj['fold']=k
        assert obj.step.tolist()==list(range(1001))
        objectives.append(obj)
        queue=[]
        for step in meta['steps']:
            folder=path/f'step{step:04d}'
            d=pd.read_csv(folder/'diagnostics.csv')
            s=pd.read_csv(folder/'views.csv')
            assert len(d)==1 and len(s)==128 and s.filename.nunique()==128
            assert (s.step==step).all() and (s.fold==k).all() and (d.step==step).all() and (d.fold==k).all()
            assert set(s[s.group=='train'].filename)==set(meta['fit'][1:])
            for half in ['A','B']:
                assert set(s[s.group==half].filename)==set(meta['halves'][half])
            assert np.isfinite(s.select_dtypes(include=np.number).values).all()
            assert (s[[f'{p}{i}' for p in ['g','b'] for i in range(4)]]>=0).all().all()
            np.testing.assert_allclose(s.mse,s[[f'loss{i}' for i in range(4)]].mean(axis=1),rtol=1e-8)
            np.testing.assert_allclose(d.objective.item(),obj.loc[obj.step==step,'train_objective'].item(),atol=1e-12)
            d['moving_variance']=np.nan
            if step%25==0:
                with np.load(folder/'fit.npz') as params:
                    image=np.abs(params['object'].astype('complex128'))**2
                queue.append(image)
                if len(queue)>5:queue.pop(0)
                if len(queue)==5:
                    center=sum(queue)/5
                    d['moving_variance']=np.mean([np.mean((a-center)**2) for a in queue])
            scores.append(s)
            diagnostics.append(d)
    metrics=pd.concat(diagnostics,ignore_index=True)
    views=pd.concat(scores,ignore_index=True)
    objectives=pd.concat(objectives,ignore_index=True)
    views.to_csv(out/'scores.csv',index=False)
    metrics.to_csv(out/'folds.csv',index=False)
    objectives.to_csv(out/'objective.csv',index=False)

def select(d,k):
    v=d.dropna(subset=['moving_variance'])
    record=np.inf
    hit=False
    for row in v.itertuples():
        if row.moving_variance<record:
            best=row.step
            record=row.moving_variance
        if row.step-best>=100:
            hit=True
            break
    return best,hit,row.step

def analyze(out):
    v=pd.read_csv(out/'scores.csv')
    d=pd.read_csv(out/'folds.csv')
    d.groupby('step',as_index=False).mean(numeric_only=True).drop(columns='fold').to_csv(out/'curves.csv',index=False)
    v['set']=np.where(v.group=='train','train','held')
    rg=v.groupby(['fold','step','ring','set'],as_index=False)[['mse','relative']].mean()
    rg.to_csv(out/'fold_rings.csv',index=False)
    rg.groupby(['step','ring','set'],as_index=False)[['mse','relative']].mean().to_csv(out/'rings.csv',index=False)
    h=v[v.set=='held'].copy()
    if len(d.fold.unique())==4:
        assert len(v)==4*53*128
        assert len(h)==53*128 and not h.duplicated(['step','filename']).any()
        t=v[v.set=='train'].groupby(['step','filename']).mse.mean().rename('in_sample')
        pairs=h[['step','fold','filename','ring','mse']].merge(t,on=['step','filename'],validate='one_to_one')
        pairs['gap_pct']=100*(pairs.mse/pairs.in_sample-1)
        pairs.to_csv(out/'paired.csv',index=False)
        pairs.groupby('step',as_index=False).agg(median_gap_pct=('gap_pct','median'),higher=('gap_pct',lambda x:(x>0).sum()),
            within_ten=('gap_pct',lambda x:(x.abs()<=10).sum())).to_csv(out/'typical.csv',index=False)
    runs=[];selected=[]
    for fold,trace in d.groupby('fold'):
        wmv,hit,t=select(trace,fold)
        for val,test in [('A','B'),('B','A')]:
            scores=h[(h.fold==fold)&(h.group==test)].pivot(index='filename',columns='step',values='mse')
            assert scores.shape==(16,53)
            val_scores=h[(h.fold==fold)&(h.group==val)].groupby('step').mse.mean()
            np.testing.assert_allclose(val_scores,trace[val],rtol=1e-9)
            pick=int(val_scores.idxmin())
            train_pick=int(trace.loc[trace.objective.idxmin(),'step'])
            record=dict(fold=fold,validation=val,scoring=test,picked=pick,wmv_step=wmv,wmv_fired=hit,wmv_checked_through=t,objective_step=train_pick)
            rows=pd.DataFrame(index=scores.index)
            for key,step in [('validation_choice',pick),('step200',200),('step1000',1000),('sampled_variance',wmv),('lowest_objective',train_pick)]:
                rows[key]=scores[step]
                record[key]=rows[key].mean()
            rows['picked']=pick;rows['fold']=fold;rows['scoring']=test
            rows['ring']=[int(n[4:6]) for n in rows.index]
            selected.append(rows.reset_index())
            runs.append(record)
    a=pd.DataFrame(runs)
    a.to_csv(out/'selection.csv',index=False)
    b=pd.concat(selected,ignore_index=True)
    assert b.filename.nunique()==len(b)
    b.to_csv(out/'choice_by_led.csv',index=False)
    compare=[]
    for key in ('step200','step1000','sampled_variance','lowest_objective'):
        compare.append(dict(reference=key,test_leds=len(b),validation_choice=b.validation_choice.mean(),
            reference_mse=b[key].mean(),percent_change=100*(b.validation_choice.mean()/b[key].mean()-1),
            lower_leds=int((b.validation_choice<b[key]).sum()),tied_leds=int((b.validation_choice==b[key]).sum()),
            lower_halves=int((a.validation_choice<a[key]).sum()),tied_halves=int((a.validation_choice==a[key]).sum())))
    stats=pd.DataFrame(compare)
    stats.to_csv(out/'choice_comparison.csv',index=False)
    print(a[['fold','validation','picked','step200','step1000','validation_choice','wmv_step','wmv_fired']].round(8).to_string(index=False))
    print(stats[['reference','percent_change','lower_leds','tied_leds','lower_halves']].round(4).to_string(index=False))
    # Paired, same-LED diagnostics at fixed comparison points. Keep all LEDs in primary scores.
    sides=h.pivot(index=['fold','ring','filename'],columns='step',values='mse')
    shift=sides[[200,1000]].reset_index().rename(columns={200:'mse_200',1000:'mse_1000'})
    shift['change']=shift.mse_1000-shift.mse_200
    shift['pct_change']=100*shift.change/shift.mse_200
    shift.to_csv(out/'late_changes.csv',index=False)
    stats=[]
    for key,mask in [('all',np.ones(len(shift),bool)),('inner',shift.ring<=2),('outer',shift.ring>=4)]+[(f'ring{i}',shift.ring==i) for i in RINGS]:
        z=shift[mask]
        loo=(z.mse_1000.sum()-z.mse_1000)/(z.mse_200.sum()-z.mse_200)
        stats.append(dict(group=key,n=len(z),step200=z.mse_200.mean(),step1000=z.mse_1000.mean(),
              change_pct=100*(z.mse_1000.mean()/z.mse_200.mean()-1),median_pct=z['pct_change'].median(),
              increased=(z.change>0).sum(),min_omit_pct=100*(loo.min()-1),max_omit_pct=100*(loo.max()-1)))
    pd.DataFrame(stats).to_csv(out/'late_summary.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path)
    p.add_argument('--out',type=Path,default=HERE/'tables')
    p.add_argument('--folds',type=int,nargs='+',default=range(4))
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    if a.results:collect(a.results,a.out,a.folds)
    analyze(a.out)
