"""Optional check of the scoring rules on the same four fitted per-LED models."""
from pathlib import Path
import json
import sys
import argparse
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',type=Path,default=HERE.parent/'imaged-no-ring3')
    parser.add_argument('--cache',type=Path,required=True)
    args=parser.parse_args()
    sys.path.insert(0,str(args.experiment))
    from score import mask_codes, amplitude, calibrate
    codes=mask_codes()
    scores=[]
    by_led=pd.read_csv(HERE.parent/'imaged-ring-loss'/'by_led.csv').query('ring!=0').copy()
    lookup={}
    results=args.experiment/'results'
    for k in range(4):
        fold=results/f'fold{k}'
        meta=json.loads((fold/'views.json').read_text())
        y=np.load(fold/'held.npy',mmap_mode='r')
        for i,name in enumerate(meta['withhold']):
            lookup[name]=(y[i],meta['max_train'])
    assert len(lookup)==128
    def evaluate(bare,y):
        target=amplitude(y)
        errors=[]
        for j in range(4):
            support=codes==j
            query=(codes>=0)&(codes!=j)
            g,b=calibrate(bare[support],y[support],True)
            errors.append(np.mean((amplitude(g*bare[query]+b)-target[query])**2))
        return np.mean(errors)
    for k in range(4):
        fold=results/f'fold{k}'
        meta=json.loads((fold/'views.json').read_text())
        y=np.load(args.cache/f'y{k}.npy',mmap_mode='r')
        p=np.load(args.cache/f'pred{k}.npy',mmap_mode='r')
        held_p=np.load(fold/'learned'/'pred.npy',mmap_mode='r')
        for i,name in enumerate(meta['withhold']):
            bare=np.maximum(0,held_p[i].astype(float))
            err=evaluate(bare,lookup[name][0].astype(float))
            saved=by_led.loc[by_led.filename==name,'held_out_mse'].item()
            assert np.isclose(err,saved,rtol=1e-9,atol=1e-14)
        for i,name in enumerate(meta['fit']):
            if name=='imG-00-00.npy':continue
            bare=np.maximum(0,p[i].astype(float))
            obs=y[i].astype(float)
            common,reference_scale=lookup[name]
            common=common.astype(float)
            np.testing.assert_allclose(obs*meta['max_train'],common*reference_scale,rtol=3e-7)
            query_mse=evaluate(bare,obs)
            common_mse=query_mse if reference_scale==meta['max_train'] else evaluate(bare,common)
            scores.append(dict(training_fold=k,filename=name,query_mse=query_mse,common_mse=common_mse))
    pd.DataFrame(scores).to_csv(HERE/'matched_appearances.csv',index=False)
    scored=pd.DataFrame(scores).groupby('filename')[['query_mse','common_mse']].mean().reset_index()
    paired=by_led.merge(scored,on='filename',validate='one_to_one')
    assert len(paired)==128
    paired.to_csv(HERE/'paired.csv',index=False)
    s=paired.groupby('ring')[['training_mse','query_mse','common_mse','held_out_mse']].mean()
    for k in ['training','query','common']:
        s[k+'_gap_pct']=100*(s.held_out_mse/s[k+'_mse']-1)
    old=pd.read_csv(HERE.parent/'imaged-ring-loss'/'sensitivity.csv').set_index('ring')
    np.testing.assert_allclose(old.to_numpy(),s.to_numpy(),atol=1e-9)
    print(s.round(7).to_string())

if __name__=='__main__':
    main()
