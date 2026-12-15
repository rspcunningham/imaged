"""Check the saved score tables, with optional reruns from raw forward predictions."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent

def recompute(study, results, out, watch=False):
    manifest=json.loads((study/'info.json').read_text())['captures']
    pos={rec['filename']:rec['led_positions'][0] for rec in manifest if rec['led_positions']}
    # Independently derive tile parity from inner tile indices.
    idx=np.arange(224)
    yy,xx=np.meshgrid(idx,idx,indexing='ij')
    ok=(idx%28>=3)&(idx%28<25)
    valid=ok[:,None]&ok[None,:]
    phase=((yy//28)%2)*2+((xx//28)%2)
    queries=[valid&(phase!=k) for k in range(4)]
    assert [q.sum() for q in queries]==[23232]*4
    def wait(p):
        if watch:
            while not p.exists():time.sleep(3)
    for k in range(4):
        path=results/f'fold{k}'
        wait(path/'meta.json')
        meta=json.loads((path/'meta.json').read_text())
        observed=np.load(path/'observed.npy').astype(float)*(meta['train_scale']/meta['center_scale'])
        names=meta['fit']+meta['withhold']
        assert len(names)==129 and len(set(names))==129
        truth=np.sqrt(np.maximum(0,observed+.01))
        records=[]
        for step in meta['steps']:
            snap=path/f'step{step:04d}'
            wait(snap/'diagnostics.csv')
            views=pd.read_csv(snap/'views.csv',float_precision='round_trip').set_index('filename').loc[names[97:]]
            assert not (views.group=='train').any()
            raw=np.load(snap/'raw.npy',mmap_mode='r')[97:].astype(float).clip(min=0)
            delta=[]
            for j,q in enumerate(queries):
                pred=raw[:,q]*views[f'g{j}'].values[:,None]+views[f'b{j}'].values[:,None]
                err=((truth[97:,q]-np.sqrt(pred+.01))**2).mean(axis=1)
                np.testing.assert_allclose(err,views[f'loss{j}'],rtol=1.e-10,atol=1.e-14)
                delta.append(abs(err-views[f'loss{j}'].to_numpy()).max())
            if step==200:
                wait(snap/'extra.csv')
                for row in pd.read_csv(snap/'extra.csv').itertuples():
                    same=[n for n in names if n[4:6]==row.filename[4:6]]
                    order=sorted(same,key=lambda n:np.arctan2(pos[n]['y'],pos[n]['x']))
                    i=order.index(row.filename)
                    near={order[i-1],order[(i+1)%len(order)]}
                    assert near=={row.neighbor_1,row.neighbor_2} and near<=set(meta['fit'])
            records.append(dict(step=step,fold=k,query_losses=32*4,max_abs_error=max(delta)))
        pd.DataFrame(records).to_csv(out/f'audit{k}.csv',index=False)
        print('Recomputed all held-out query scores for fold',k,flush=True)

def check(path):
    def read(name):
        return pd.read_csv(path/(name+'.csv'),float_precision='round_trip')
    def combine(tag):
        return pd.concat([read(f'{tag}{k}') for k in range(4)])
    def close(a,b):
        np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-13)
    c=read('curves').set_index('step')
    f=read('folds')
    h=read('scores')
    s=read('selection')
    x=read('controls')
    choices=read('choice_by_led')
    assert len(h)==27136 and len(f)==212 and len(s)==8 and len(c)==53 and len(read('objective'))==4004
    assert not h.duplicated(['step','fold','filename']).any()
    assert set(h.ring)=={1,2,4,5,6}
    assert not h.filename.str.startswith('imG-03-').any()
    assert choices.filename.nunique()==len(choices)==128 and len(read('partitions'))==8192
    assert len(read('transfer_by_fold'))==72
    assert len(read('region_scores'))==len(x)==6784
    assert len(read('paired'))==6784
    close(h[h.group=='train'].groupby('step').mse.mean(),c.train)
    kept=h[h.group!='train']
    close(kept.groupby('step').mse.mean(),c.held)
    assert kept.groupby('step').filename.nunique().eq(128).all()
    close(x.groupby('step').mse.mean(),c.held)
    assert not x.duplicated(['step','filename']).any()
    assert x.groupby('filename').calibrated_interpolation.nunique().eq(1).all()
    assert set(s.validation)=={'A','B'} and (s.validation!=s.scoring).all()
    for row in s.itertuples():
        v=kept[kept.fold==row.fold]
        selected=v[v.group==row.validation].groupby('step').mse.mean().idxmin()
        assert row.picked==selected
        test=v[(v.group==row.scoring)&(v.step==selected)]
        assert len(test)==16
        close(test.mse.mean(),row.validation_choice)
        close(choices.set_index('filename').loc[test.filename].validation_choice,test.mse)
    q=combine('audit')
    assert len(q)==212 and q.query_losses.sum()==27136 and q.max_abs_error.max()<1e-12
    print('Recomputed',q.query_losses.sum(),'held-out mask losses, max absolute discrepancy',q.max_abs_error.max())
    t=combine('check')
    assert (t.comparison=='direct').sum()==120 and t.relative_l2.max()<1e-4
    assert (t.comparison=='previous').sum() in [0,128]
    print(t.groupby('comparison').relative_l2.agg(['size','max']).to_string())
    if (path/'reference200.csv').exists():
        ref=read('reference200')
        assert len(ref)==512
        a=ref.merge(h[h.step==200],on=['filename','fold'],validate='one_to_one')
        assert len(a)==512 and ((a.role=='fit')==(a.group=='train')).all()
        np.testing.assert_allclose(a.matched,a.mse,rtol=1e-4)
        print('Largest fractional change from earlier matched step 200 scores',abs(a.mse/a.matched-1).max())
    print('Passed coverage, summary, split, selection and validation checks.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tables',type=Path,default=HERE/'tables')
    p.add_argument('--study',type=Path,default=HERE)
    p.add_argument('--results',type=Path)
    p.add_argument('--watch',action='store_true')
    a=p.parse_args()
    if a.results:
        recompute(a.study,a.results,a.tables,a.watch)
    if not a.watch:check(a.tables)
