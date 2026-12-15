"""Within-LED comparisons and matched objective diagnostics for each fold."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
TAB=ROOT/'tables'
KEY=['fold','filename','ring','step']
LOSSES=['mse','edge','g8','g9','white']
def compare_views(df):
    pairs=[]; summaries=[]
    ref=df.loc[df.arm=='SN',KEY+LOSSES]
    for arm,data in df.loc[df.arm!='SN'].groupby('arm'):
        pair=data[KEY+LOSSES].merge(ref,on=KEY,suffixes=('','_ref'),validate='1:1').assign(arm=arm)
        assert len(pair)==len(data)
        for key in LOSSES:
            pair[key+'_delta']=pair[key]-pair[key+'_ref']
            pair[key+'_pct']=100*pair[key+'_delta']/pair[key+'_ref']
        pairs.append(pair)
        for step,group in pair.groupby('step'):
            byring={f'ring{k}':v for k,v in group.groupby('ring')}
            byfold={f'fold{k}':v for k,v in group.groupby('fold')}
            for tag,sub in dict(all=group,outer=group[group.ring>=4],**byring,**byfold).items():
                for key in LOSSES:
                    diff=sub[key+'_delta']
                    percent=sub[key+'_pct']
                    sums=sub[key+'_ref'].sum()
                    leave=100*(diff.sum()-diff)/(sums-sub[key+'_ref'])
                    summaries.append(dict(arm=arm,step=step,group=tag,metric=key,n=len(sub),lower=int((diff<0).sum()),
                        baseline=sub[key+'_ref'].mean(),variant=sub[key].mean(),delta=diff.mean(),
                        change_pct=100*diff.sum()/sums,median_pct=percent.median(),median_delta=diff.median(),
                        min_leave_one_out_pct=leave.min(),max_leave_one_out_pct=leave.max(),
                        best=sub.loc[diff.idxmin(),'filename'],worst=sub.loc[diff.idxmax(),'filename']))
    if not pairs:return
    pd.concat(pairs,ignore_index=True).to_csv(TAB/'pairs.csv',index=False)
    pd.DataFrame(summaries).to_csv(TAB/'paired.csv',index=False)

def at_loss(trace,sn):
    hit=np.flatnonzero(trace.loss<=sn.loss)
    row=dict(tag=trace.tag.iloc[0],fold=sn.fold,reference_step=sn.step,target=sn.loss,
             baseline_halo=sn.halo,reached=len(hit)>0)
    if len(hit)==0:return row
    i=hit[0]
    assert i>0
    a=trace.iloc[i-1];b=trace.iloc[i]
    frac=np.log(a.loss/sn.loss)/np.log(a.loss/b.loss)
    assert 0<=frac<=1
    v=a.halo+(b.halo-a.halo)*frac
    row.update(cross_step=a.step+frac,halo=v,delta_pp=100*(v-sn.halo),before_step=a.step,
          before_halo=a.halo,before_loss=a.loss,after_step=b.step,after_halo=b.halo,after_loss=b.loss)
    return row

def traces(complete):
    baseline=pd.read_csv(TAB/'baseline_trace.csv')
    curves=[baseline];equal=[]
    for path in sorted((ROOT/'results').glob('fold*/*/trace.csv')):
        trace=pd.read_csv(path).dropna()
        if complete:
            assert (path.parent/'done').exists()
            assert np.array_equal(trace.step,np.arange(1001))
            assert np.isfinite(trace.select_dtypes('number')).all().all()
        k=trace.fold.iloc[0]
        curves.append(trace[baseline.columns])
        if trace.tag.iloc[0]!='replay':
            for sn in baseline.loc[(baseline.fold==k)&(baseline.step.isin([200,500,1000]))].itertuples():
                equal.append(at_loss(trace,sn))
    if complete:assert len(curves)==8
    curve=pd.concat(curves,ignore_index=True)
    curve.to_csv(TAB/'trajectories.csv',index=False)
    pd.DataFrame(equal).to_csv(TAB/'equal_loss.csv',index=False)

def pool(df,complete):
    cols=['halo','trough','white_mean','peak','ratio6','pupil_na','objective','held','edge','g9_outer','g9_median',
          'g8_outer','g8_median','white_cv','filtered_full','filtered_inner','a_zero','a_one']
    paired=df[df.arm.isin(['DS','SN'])]
    present=paired.groupby(['step','fold']).arm.transform('size')==2
    comp=paired.loc[present].groupby(['step','arm'])
    mean=comp[cols].mean()
    mean.insert(0,'folds',comp.size())
    if complete:assert len(mean)==6 and (mean.folds==4).all()
    mean.to_csv(TAB/'pooled.csv')
    print(mean[['folds','halo','trough','ratio6','held','edge','g9_outer','g9_median']].round(7).to_string())
    arm=df[(df.fold==0)&(df.arm!='replay')]
    arm[['step','arm']+cols].to_csv(TAB/'factorial.csv',index=False)

def main(complete):
    traces(complete)
    compare_views(pd.read_csv(TAB/'views.csv'))
    pool(pd.read_csv(TAB/'summary.csv'),complete)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--complete',action='store_true')
    main(ap.parse_args().complete)
