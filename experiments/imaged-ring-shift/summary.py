"""Validate paired comparisons and summarize conditions, guards, edits and held-out metrics."""
import numpy as np,pandas as pd
from pathlib import Path
import json
R=Path(__file__).resolve().parent
T=R/'tables'
def table(n):return pd.read_csv(T/(n+'.csv'))
def collect(k):
    return pd.concat([pd.read_csv(p) for p in sorted(T.glob(k+'_pos*.csv'))],ignore_index=True)
def main():
    geo=table('geometry').set_index('tag')
    sm=table('summary')
    checks=collect('check')
    test=collect('test')
    edits=collect('intervention')
    keys=['tag','gain','step']
    assert len(sm)==80 and len(geo)==5 and len(checks)==20
    assert len(test)==640 and np.array_equal(np.sort(test.ring.unique()),[1,2,4,5,6])
    assert not test.duplicated(keys+['led']).any()
    assert len(edits)==120 and not edits.duplicated(keys+['edit']).any()
    assert (table('direct').shape[0]==177) and table('direct').ref_error.max()<1e-4
    assert np.isclose(geo.outer_peak.min(),geo.outer_peak.max())
    assert np.allclose(np.diff(geo.boundary),3.7,atol=.001)
    assert checks.relative.max()<1e-4 and checks.max_grad_rel.max()<.001
    grouped=test.groupby(keys+['ring'])[['held','held_global']].mean()
    grouped.reset_index().to_csv(T/'held_by_ring.csv',index=False)
    assert np.allclose(sm[sm.gain=='known'].outer,1)
    assert np.ptp(sm[sm.step==0].peak_plain)<1.e-7
    for name in sm.arm.unique():
        curve=pd.read_csv(R/'results'/name/'trace.csv')
        assert (curve.step==np.arange(1001)).all() and np.isfinite(curve.loss).all()
    sm=sm.set_index(keys)
    checks=checks.set_index(keys)
    assert np.allclose(sm.loc[checks.index].loss,checks.loss,rtol=1e-4,atol=1e-11)
    shifts=table('peaks')
    shifts=shifts[shifts.step!='delta'].copy()
    shifts.step=shifts.step.astype(int)
    summary=sm.join(checks[['held','held_global']]).join(shifts.set_index(keys)).join(geo,on='tag')
    b=table('bands')
    for label,name in [('37-60','mid'),('61-82','outerband'),('83-650','beyond')]:
        c=b[b.band==label].set_index(keys)[['rms_ratio','projection','cosine','relative_error']]
        summary=summary.join(c.add_prefix(name+'_'))
    summary=summary.reset_index()
    summary=summary[summary.step.isin([200,1000])].sort_values(['step','gain','radius'])
    summary['half_spacing']=summary.period_pixels/2
    select='tag radius boundary outer_peak gain step peak_plain peak_true_white trough_plain peak_at trough_at half_spacing positive white_cv g9_rmse g9_projection intensity_rmse complex_rel mid_rms_ratio mid_projection mid_relative_error outerband_rms_ratio beyond_rms_ratio beyond_projection beyond_cosine outer gain_r6 blank3_peak blank10_peak blank18_peak blank26_peak rim_peak rim_center rim_37to60 rim_sum contrast_37to60 contrast_sum loss held held_global'.split()
    summary=summary[select]
    assert not summary.isnull().values.any()
    summary.to_csv(T/'comparison.csv',index=False)
    j=edits.set_index(keys+['edit'])
    base=edits[edits.edit=='fitted'].set_index(keys)
    assert np.allclose(base.rim,sm.loc[base.index].peak_plain,atol=1.e-7)
    assert np.allclose(base.train,sm.loc[base.index].loss,atol=1.e-10)
    assert np.allclose(base.held,checks.loc[base.index].held,rtol=1e-6)
    hybrids=table('hybrids')
    for name,bedit in [('zero83','zero'),('restore83','restore')]:
        x=edits[(edits.edit==name)&(edits.step==1000)].set_index(keys[:2]).sort_index()
        y=hybrids[(hybrids.repair==bedit)&(hybrids.band=='83+')].set_index(keys[:2]).sort_index()
        assert np.allclose(x.rim,y.rim,atol=1.e-7)
    for name in ['train','held','held_df','held_global','interior_train','interior_held']:
        if name not in edits:continue
        edits[name+'_pct']=100*(edits[name]/edits.set_index(keys).index.map(base[name]).values-1)
    edits['drim']=edits.rim-edits.set_index(keys).index.map(base.rim).values
    edits.to_csv(T/'edits.csv',index=False)
    report=edits.groupby(['step','gain','edit'])[['rim','trough','mean_curve_peak','rmse','g9','train','held','train_pct','held_pct','interior_train_pct','interior_held_pct']].mean()
    report.reset_index().to_csv(T/'edit_means.csv',index=False)
    hyb=hybrids.groupby(['gain','band','repair'])[['rim','trough','g9','rmse','drim','dtrough','dg9','drmse']].mean()
    hyb.reset_index().to_csv(T/'oracle_means.csv',index=False)
    print(summary['boundary gain step peak_plain trough_plain half_spacing g9_rmse mid_rms_ratio beyond_cosine blank10_peak rim_peak rim_center'.split()].round(4).to_string(index=False))
    print(report.loc[1000].round(6).to_string())
    print('Direct optical check, maximum relative error',table('direct').ref_error.max())
    print('Fitted loss check, maximum relative error',checks.relative.max())
    print('Gradient check, maximum relative error',checks.max_grad_rel.max())
    print('All checks passed.')
if __name__=='__main__':main()
