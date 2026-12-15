"""Audit paired inputs and scores independently of conclusions."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent
T=R/'tables'
KEY=['fold','filename','step']
def rel(a,b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))

def check(complete=False):
    held=[];counts={}
    for k in range(4):
        path=R/'inputs'/f'fold{k}'
        meta=json.loads((path/'meta.json').read_text())
        a,b=meta['fit'],meta['withhold']
        assert len(a)==97 and len(b)==32 and not set(a)&set(b)
        assert a[0]=='imG-00-00.npy'
        assert all(int(v[7:9])%4==k for v in b)
        assert not any(v.startswith('imG-03-') for v in a+b)
        assert len(set(a+b))==129
        counts[k]=set(a+b)
        held.extend(b)
        for tag,src in [('DN','SN'),('SS','DS'),('replay','SN')]:
            if k:continue
            base=R/'results'/'fold0'
            with np.load(base/tag/'0000.npz') as p,np.load(base/src/'0000.npz') as q:
                for key in ['object','pupil','gains','offsets','cutoff']:
                    assert np.allclose(p[key],q[key],atol=1e-7), (tag,key)
    assert len(set(held))==len(held)==128
    assert all(q==counts[0] for q in counts.values())
    df=pd.read_csv(T/'summary.csv')
    views=pd.read_csv(T/'views.csv')
    assert not df.duplicated(['fold','arm','step']).any()
    assert not views.duplicated(['arm','step','filename']).any()
    assert len(views)==len(df)*32
    assert (views.ring>=4).sum()==len(df)*27
    assert np.isfinite(views.select_dtypes('number')).all().all()
    assert np.isfinite(df.select_dtypes('number')).all().all()
    if complete:
        assert len(df)==33 and len(views)==1056
        assert (((views.arm=='DS') & (views.step==1000)).sum()==128)
        assert len(pd.read_csv(T/'pairs.csv'))==21*32
    reference=pd.read_csv(T/'reference_scores.csv')
    scores=views[views.arm=='SN'].merge(reference,on=KEY,validate='1:1',suffixes=('','_ref'))
    assert len(scores)==384
    diff={key:float(abs(scores[key]/scores[key+'_ref']-1).max()) for key in ['mse','g8','g9','white','edge']}
    assert max(diff.values())<1e-5
    orig=pd.read_csv(T/'baseline_trace.csv')
    comp=df[df.arm=='SN'].merge(orig,on=['step','fold'],validate='1:1',suffixes=('','_ref'))
    assert len(comp)==12
    assert np.allclose(comp.halo,comp.halo_ref,atol=1e-7)
    assert np.allclose(comp.ratio6,comp.ratio6_ref,atol=1e-6)
    errs=json.loads((T/'projection_check.json').read_text())
    maxerr=max(q['relative_error'] for q in errs)
    assert maxerr<1e-5 and len(errs)==len(df)
    control=[]
    for step in df[df.arm=='replay'].step:
        v=df[(df.fold==0)&(df.step==step)].set_index('arm')
        parent=R/'results'/'fold0'
        with np.load(parent/'SN'/f'{step:04}.npz') as ref,np.load(parent/'replay'/f'{step:04}.npz') as replay:
            rd={key:rel(replay[key],ref[key]) for key in ['object','pupil','gains','offsets']}
            a,b=ref['pupil'].astype(complex),replay['pupil'].astype(complex)
            rd['phase_aligned_pupil']=rel(b*np.exp(1j*np.angle(np.vdot(b,a))),a)
        control.append(dict(step=int(step),rel_diff=rd,halo_pp=100*(v.loc['replay','halo']-v.loc['SN','halo']),
                       train_rel=v.loc['replay','objective']/v.loc['SN','objective']-1,
                       held_rel=v.loc['replay','held']/v.loc['SN','held']-1))
    if complete:
        assert len(control)==3
        assert len(pd.read_csv(T/'equal_loss.csv'))==18
        assert (pd.read_csv(T/'pooled.csv').folds==4).all()
    report=dict(complete=complete,distinct_leds_held=len(held),endpoint_rows=len(df),
                held_view_rows=len(views),max_training_relative_error=maxerr,
                max_archived_score_relative_error=diff,replay=control)
    (T/'audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=='__main__':
    import sys
    check('--complete' in sys.argv)
