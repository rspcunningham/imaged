"""Check archive consistency and report validation conditional on the simulation."""
from pathlib import Path
import csv
import json
import numpy as np
D=Path(__file__).resolve().parent
S=D.parent/'imaged-synthetic'
def read(n):
    return list(csv.DictReader((D/(n+'.csv')).open()))
def checks():
    paths=read('paths')
    verify={}
    split=json.loads((S/'split.json').read_text())
    assert len(set(split['withhold'])&set(split['fit']))==0
    assert (len(split['fit']),len(split['withhold']))==(97,32)
    assert all(n[4:6]!='03' for n in split['fit']+split['withhold'])
    for step in ['200','1000']:
        q=[v for v in paths if v['step']==step]
        for metric in ['train','test','field_rmse','halo']:
            assert (np.diff([float(v[metric]) for v in q])<0).all()
            assert float(q[-1][metric])<2.e-6
        assert float(q[-1]['train'])==float(q[-1]['test'])==0.
    verify['path_samples_per_checkpoint']=len(q)
    verify['true_replay_mse']=float(q[-1]['train'])
    dim=read('dimension')[-1]
    a=np.load(S/'truth.npz')
    v=int(((a['amplitude']==.55)&(a['phase']==0)).sum())
    verify.update(white_zero_phase_pixels=v,restricted_nullity_lower=v-int(dim['real_bound']))
    assert v>int(dim['real_bound'])
    raw=read('sensitivity')
    select=lambda k:next(float(x['raw_rms']) for x in raw if x['period']==str(k))
    verify['rms_ratio_16_vs_4']=select(16)/select(4)
    assert all(abs(float(v['true_input_distance'])-1)<1e-4 for v in raw)
    assert len(read('scenes'))==8
    vals={v['name']:v for v in read('evaluation')}
    assert vals['truth']['train']==vals['truth']['test']=='0.0'
    errors=[]
    for method in ['sa','dg']:
        log=read('refine_'+method)
        for v in log:
            key='cnn_'+method+'_'+v['step']
            if key in vals:
                errors.append(abs(float(v['loss'])/float(vals[key]['train'])-1))
    verify['hybrid_replay_count']=len(errors)
    verify['max_relative_replay_difference']=max(errors)
    assert len(errors)==10 and max(errors)<1.e-3
    (D/'checks.json').write_text(json.dumps(verify,indent=2))
    print(verify)
if __name__=='__main__':checks()
