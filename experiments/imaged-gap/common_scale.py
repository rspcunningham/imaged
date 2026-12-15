"""Evaluate all four frozen fits for each LED on the same intensity scale.

The reference is the brightest pixel in the central capture (in every fit).
'scale_only' changes units of observed/predicted intensities, keeping the
original fitted coefficients and each series' original pixel selection.
'matched' recalibrates gain and offset on support for every candidate, and
evaluates all candidates on exactly the same queries at that reference scale.
"""
import argparse
import json
import sys
from pathlib import Path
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
    masks=[(codes==j,(codes!=j)&(codes>=0)) for j in range(4)]
    saved=pd.read_csv(HERE.parent/'imaged-ring-loss'/'training_by_fold.csv').set_index(['fold','filename'])
    ref_data=pd.read_csv(HERE/'paired.csv').set_index('filename')
    obs={}
    results=args.experiment/'results'
    reference=None
    metadata=[]
    for k in range(4):
        d=results/f'fold{k}'
        meta=json.loads((d/'views.json').read_text())
        y=np.load(args.cache/f'y{k}.npy',mmap_mode='r')
        idx=meta['fit'].index('imG-00-00.npy')
        if reference is None:
            reference=meta['max_train']*float(y[idx].max())
        assert np.isclose(reference,meta['max_train']*float(y[idx].max()),rtol=2.e-7)
        largest=meta['fit'][int(np.argmax(y.max(axis=(1,2))))]
        metadata.append(dict(fold=k,train_max=meta['max_train'],train_brightest=largest,center_max=reference))
        held=np.load(d/'held.npy',mmap_mode='r')
        for i,name in enumerate(meta['withhold']):
            assert name not in obs
            obs[name]=held[i].astype(float)*(meta['max_train']/reference)
    pd.DataFrame(metadata).to_csv(HERE/'normalizers.csv',index=False)
    assert len(obs)==128
    rows=[]
    for k in range(4):
        d=results/f'fold{k}'
        meta=json.loads((d/'views.json').read_text())
        scale=meta['max_train']/reference
        params=np.load(d/'learned'/'parameters.npz')
        rot=pd.read_csv(d/'learned'/'phases.csv').query("calibration=='affine'").set_index(['filename','phase'])
        for group,pfile in [('fit',args.cache/f'pred{k}.npy'),('withhold',d/'learned'/'pred.npy')]:
            p=np.load(pfile,mmap_mode='r')
            for i,name in enumerate(meta[group]):
                if name=='imG-00-00.npy':continue
                assert name in obs and int(name[4:6])!=3
                r=ref_data.loc[name]
                assert (k==r.held_out_fold)==(group=='withhold')
                bare=np.maximum(p[i].astype(float),0)
                target=obs[name]
                a=amplitude(target)
                if group=='fit':
                    pred=bare*float(params['gains'][i])+float(params['offsets'][i])
                    check=np.mean((amplitude(pred)-amplitude(target/scale))**2)
                    assert np.isclose(check,saved.loc[(k,name),'training_mse'],rtol=3e-6,atol=1e-12)
                    scale_only=np.mean((amplitude(pred*scale)-a)**2)
                same=[]; rescaled=[]
                for j,(support,query) in enumerate(masks):
                    gain,offset=calibrate(bare[support],target[support],True)
                    same.append(np.mean((amplitude(bare[query]*gain+offset)-a[query])**2))
                    if group=='withhold':
                        c=rot.loc[name,j]
                        pred=bare[query]*c.gain+c.offset
                        rescaled.append(np.mean((amplitude(pred*scale)-a[query])**2))
                if group=='withhold':
                    scale_only=np.mean(rescaled)
                rows.append(dict(filename=name,fold=k,role=group,scale_only=scale_only,matched=np.mean(same)))
    z=pd.DataFrame(rows)
    assert len(z)==512 and not z.duplicated(['filename','fold']).any()
    z.to_csv(HERE/'fixed_scale_appearances.csv',index=False)
    print(pd.DataFrame(metadata))
    for col in ['scale_only','matched']:
        t=z[z.role=='fit'].groupby('filename')[col].mean()
        h=z[z.role=='withhold'].set_index('filename')[col]
        a=ref_data.copy()
        a['pct']=100*(h/t-1)
        a['worse']=a.pct>0
        a['delta']=h-t
        print('\n',col,'median',a.pct.median(),'worse',a.worse.sum(),'within 10%',(a.pct.abs()<=10).sum(),'pooled gap',100*(h.sum()/t.sum()-1))
        print(a.groupby('held_out_fold').agg({'worse':'sum','pct':'median','delta':'sum'}).round(6))
        print(a.groupby('ring').agg({'worse':'sum','pct':'median','delta':'sum'}).round(6))
        print(a.nlargest(5,'delta')[['pct','delta']].round(6))
        idx=a.nlargest(5,'delta').index
        print('after top 5',100*(h.drop(idx).sum()/t.drop(idx).sum()-1))
        print('higher than each', (h>z[z.role=='fit'].groupby('filename')[col].max().reindex(h.index)).sum())
if __name__=='__main__':
    main()
