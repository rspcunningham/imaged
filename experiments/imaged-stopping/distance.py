"""How dependent is the image-only baseline on the nearest training LEDs?"""
from pathlib import Path
import argparse
import json
import pandas as pd
import numpy as np
from evaluate import view_score, VALID, amplitude

def compute(results,out):
    results_by_led=[]
    for k in range(4):
        path=results/f'fold{k}'
        meta=json.loads((path/'meta.json').read_text())
        y=np.load(path/'observed.npy').astype(float)*(meta['train_scale']/meta['center_scale'])
        train=meta['fit']
        for j,name in enumerate(meta['withhold'],97):
            ring=int(name[4:6])
            num=int(name[7:9])
            same=[i for i,s in enumerate(train) if s[4:6]==name[4:6]]
            n=4*len(same)//3
            row=dict(fold=k,filename=name,ring=ring,spacing_deg=360/n)
            for gap in (1,2,3):
                inds=[train.index(f'imG-{ring:02d}-{(num+a)%n:02d}.npy') for a in [-gap,gap]]
                assert len(set(inds))==2 and set(inds)<=set(same)
                p=y[inds].mean(axis=0).clip(min=0)
                row[f'pair{gap}']=view_score(p,y[j])['mse']
                if gap==1:row['uncalibrated_pair1']=np.mean((amplitude(p[VALID])-amplitude(y[j,VALID]))**2)
            row['ring_mean']=view_score(y[same].mean(axis=0).clip(min=0),y[j])['mse']
            results_by_led.append(row)
    a=pd.DataFrame(results_by_led)
    assert len(a)==a.filename.nunique()==128
    a.to_csv(out/'neighbors.csv',index=False)

def summarize(out):
    table=pd.read_csv(out/'neighbors.csv')
    c=pd.read_csv(out/'controls.csv')
    t=table.merge(c[c.step==200],on=['fold','filename','ring'],validate='one_to_one')
    np.testing.assert_allclose(t.pair1,t.calibrated_interpolation,rtol=1e-8)
    t['step200']=t.mse
    t=t.merge(c[c.step==1000][['filename','mse']].rename(columns=dict(mse='step1000')),on='filename',validate='one_to_one')
    t=t.merge(pd.read_csv(out/'choice_by_led.csv')[['filename','validation_choice']],on='filename',validate='one_to_one')
    keys=['pair1','pair2','pair3','ring_mean','uncalibrated_pair1','step200','step1000','validation_choice','angular','median','flat']
    rows=[]
    for group,u in [('all',t)]+list(t.groupby('ring')):
        row=dict(ring=group,n=len(u))
        row.update(u[keys].mean().to_dict())
        for key in keys[1:]:
            row['pair1_beats_'+key]=(u.pair1<u[key]).sum()
        rows.append(row)
    summary=pd.DataFrame(rows)
    summary.to_csv(out/'neighbor_comparison.csv',index=False)
    print((summary.set_index('ring')[keys]*1000).round(5).to_string())

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path)
    parser.add_argument('--tables',type=Path,default=Path(__file__).resolve().parent/'tables')
    parser.add_argument('--compute-only',action='store_true')
    a=parser.parse_args()
    if a.results:compute(a.results,a.tables)
    if not a.compute_only:summarize(a.tables)
