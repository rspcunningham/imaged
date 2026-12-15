"""Paired step / loss comparisons, including log-loss crossing interpolation."""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
P=Path(__file__).resolve().parent
CODES=['sa','da','sg','dg']
STARTS=['native','smooth']
CHECKS=[0,5,10,20,50,100,200,500,750,1000]
LEVELS=[m*10.**(-n) for n in range(4,11) for m in [5,2,1] if n!=4 or m<5]
TEST=['halo','halo_abs','trough','mean_curve_peak','dark_rms','dark_adjacent','clear_2','dark_zero','planted']
def match(t,level):
    idx=np.where(t.loss<=level)[0]
    if not len(idx) or idx[0]==0:return
    j=idx[0]
    pre,post=t.iloc[j-1],t.iloc[j]
    assert pre.loss>level and post.loss<=level
    frac=np.log(pre.loss/level)/np.log(pre.loss/post.loss)
    nearest=pre if frac<.5 else post
    out=dict(mse=level,step=pre.step+frac,lo_update=int(pre.step),hi_update=int(post.step),
             pre_mse=pre.loss,post_mse=post.loss,nearest_step=int(nearest.step),nearest_mse=nearest.loss,
             nearest_halo=nearest.halo,before_halo=pre.halo,after_halo=post.halo)
    for name in TEST:out[name]=pre[name]+frac*(post[name]-pre[name])
    return out
def contrasts(df,xcol):
    rows=[]
    for (st,x),frame in df.groupby(['start',xcol]):
        if set(frame.method)!=set(CODES):continue
        z=frame.set_index('method')
        for label,pairs in [('Sigmoid minus direct, Adam',[('sa','da')]),('Sigmoid minus direct, GD',[('sg','dg')]),
            ('Adam minus GD, sigmoid',[('sa','sg')]),('Adam minus GD, direct',[('da','dg')]),
            ('Interaction',[('sa','da'),('dg','sg')])]:
            row={'start':st,xcol:x,'comparison':label}
            for field in TEST:row[field]=sum(z.loc[a,field]-z.loc[b,field] for a,b in pairs)
            rows.append(row)
    return pd.DataFrame(rows)
def main(final=False):
    allframes=[];cross=[]
    for start in STARTS:
        for code in CODES:
            name=start+'_'+code
            dest=P/'fits'/name
            if not (dest/'trace.csv').exists():continue
            t=pd.read_csv(dest/'trace.csv').dropna()
            if final:
                assert len(t)==1001 and (dest/'done').exists()
                assert np.array_equal(t.step.to_numpy(),np.arange(1001))
                assert np.isfinite(t.values).all() and (t.loss>0).all()
            for level in LEVELS:
                rec=match(t,level)
                if rec:cross.append(dict(start=start,method=code,**rec))
            allframes.append(t.assign(start=start,method=code))
    trace=pd.concat(allframes,ignore_index=True)
    sub=trace[trace.step.isin(CHECKS)].copy()
    mt=pd.DataFrame(cross)
    if final:
        assert len(trace)==8008 and len(sub)==len(CHECKS)*8
        assert all(q.loss.max()-q.loss.min()==0 for _,q in trace[trace.step==0].groupby('start'))
        for _,q in trace[trace.step==0].groupby('start'):
            assert q.halo.max()==q.halo.min()
    for key,df in [('by_step',sub),('by_loss',mt),('step_contrasts',contrasts(sub,'step')),('loss_contrasts',contrasts(mt,'mse'))]:
        df.to_csv(P/'tables'/(key+'.csv'),index=False)
    print('Mean peak above white (%)')
    print((sub.pivot(index=['start','method'],columns='step',values='halo')*100).round(2).to_string())
    if len(mt):
        print('First downward crossing (%)')
        print((mt.pivot(index=['start','method'],columns='mse',values='halo')*100).round(2).to_string())
    return trace,mt
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--final',action='store_true')
    main(ap.parse_args().final)
