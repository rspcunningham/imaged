"""Confirm that interventions, rates, crossings and solver checks are paired."""
from pathlib import Path
import json,sys,os
import pandas as pd
from measure import P,metrics,WHITE,Y,X,u,np
from compare import STARTS,CODES
def table(n):return pd.read_csv(P/'tables'/(n+'.csv'))
def check():
    probes=table('validation')
    assert len(probes)==48
    assert len(table('held_led'))==48*32
    assert (probes.held>0).all()
    assert np.isfinite(probes.held).all()
    assert probes.rel_diff.max()<.005
    r=table('replay')
    assert len(r)==7 and r.step.max()==1000 and r.relative_amp_delta.max()<1e-4
    v=table('diagnostics')
    assert len(v)==56
    init={}
    detail=[]
    rates={'sa':(.1,1e-8),'sg':(48*576**2,0.),'da':(.025,4e-8),'dg':(3*576**2,0.)}
    m=table('by_loss')
    for start in STARTS:
        for method in CODES:
            name=start+'_'+method
            f=P/'fits'/name
            cfg=json.loads((f/'config.json').read_text())
            assert cfg['method']==method and cfg['start']==start and cfg['steps']==1000
            assert (cfg['learning_rate'],cfg['eps'])==rates[method]
            initial=np.load(f/'0000.npy')
            if start not in init:init[start]=initial
            assert np.array_equal(init[start],initial)
            assert len(list(f.glob('*.npy')))==18
            trace=pd.read_csv(f/'trace.csv')
            assert len(trace)==1001 and np.isfinite(trace.values).all()
            pilot=pd.read_csv(P/'pilots'/f'{name}.csv')
            pre=trace.iloc[:21]
            assert len(pilot)==21
            rel=abs(pre.loss/pilot.loss-1.)
            peak=abs(pre.halo-pilot.halo)
            assert rel.max()<1e-4 and peak.max()<1e-5,(name,rel.max(),peak.max())
            for row in m[(m.start==start)&(m.method==method)].itertuples():
                j=int(row.hi_update)
                assert trace.loss[:j].min()>row.mse and trace.loss[j]<=row.mse
                assert min(trace.halo[j-1:j+1])-1e-9<=row.halo<=max(trace.halo[j-1:j+1])+1e-9
            detail.append(dict(start=start,method=method,loss_max_relative_difference=rel.max(),peak_max_absolute_difference=peak.max(),
                           minimum_training_mse=trace.loss.min(),last_training_mse=trace.loss.iloc[-1],
                           largest_increase=trace.loss.pct_change().max(),n_increases=(trace.loss.diff()>0).sum()))
    assert (init['smooth'][Y[:,14:28],X[:,14:28]]<=init['smooth'].max()).all()
    assert np.max(init['smooth'][Y[:,14:28],X[:,14:28]])**2<metrics(init['smooth'])['white']
    assert not np.array_equal(init['smooth'],init['native'])
    assert len(table('edges').query('kind=="plain"'))==56*12
    assert len(table('bars').query('group==9'))==56*6
    c=pd.DataFrame(detail)
    c.to_csv(P/'tables'/'audit.csv',index=False)
    print('All optimizer, starting-field, crossing, region and replay checks passed.')
    print(c.to_string(index=False))
    print('Maximum relative loss discrepancy',probes.rel_diff.max())
if __name__=='__main__':check()
