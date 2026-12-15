"""Check identity of measurements and old scores plus model and factorial consistency."""
from summarize import *
import hashlib
def check():
    log={}
    seen=set(); ids=None
    for k in range(4):
        fold=D/'inputs'/f'fold{k}'
        fn=json.loads((fold/'names.json').read_text())
        assert len(set(fn))==129 and all(n[4:6]!='03' for n in fn)
        assert not seen.intersection(fn[97:])
        seen.update(fn[97:])
        obs=np.load(fold/'observed.npy')
        assert obs.shape==(129,224,224) and np.isfinite(obs).all()
        x=obs[np.argsort(fn)]/obs[0].max()
        if ids is None: ref=x;ids=sorted(fn)
        assert sorted(fn)==ids and np.allclose(x,ref,atol=2e-6)
        log[f'fold{k}_sha256']=hashlib.sha256(obs.tobytes()).hexdigest()
    assert len(seen)==128 and set(ids[1:])==seen
    log['unique_held_out']=len(seen)
    s=pd.read_csv(T/'scores.csv'); l=pd.read_csv(T/'led.csv')
    z=pd.read_csv(T/'bars.csv')
    assert s[['fold','arm','step']].duplicated().sum()==0
    assert len(s)==108 and len(l)==3456
    assert np.isfinite(s[metrics[:30]]).all().all()
    assert s.query('arm!="Old"').groupby(['step','fold']).size().eq(8).all()
    assert l.query('step==1000').groupby('arm').filename.nunique().eq(128).all()
    assert l.groupby(['step','arm']).apply(lambda v:(v.ring>3).sum(),include_groups=False).eq(108).all()
    assert l.groupby(['step','arm']).size().eq(128).all()
    assert z.query('registration=="bf" and shift==0 and scale==1').shape[0]==6*108
    report=pd.read_csv(T/'effects.csv')
    assert len(report.query('metric=="halo" and n==16'))==9
    log['max_relative_replay_error']=s.relative_difference.max()
    assert s.relative_difference.max()<1e-5
    log['training_replays']=len(s)
    log['held_out_predictions']=len(l)
    for a,b,v,idx in [('old_objects',s,['halo','corr','gaps','local'],['step','fold']),
                    ('old_led',l,['mse','g9'],['step','fold','filename']),
                    ('old_detail',l,['detail'],['step','fold','filename'])]:
        expected=pd.read_csv(D/'evaldata'/f'{a}.csv')
        joined=expected.merge(b.query('arm=="Old"'),on=idx,validate='one_to_one')
        assert len(joined)==len(expected)
        for key in v:
            err=abs(joined[key+'_x']-joined[key+'_y']).max()
            assert err<1e-7,(key,err)
            log['archive_error_'+key]=float(err)
    v=pd.read_csv(T/'frozen_led.csv').query('mode=="original"')
    j=l.query('step==1000').merge(v,on=['arm','fold','filename'],validate='one_to_one',suffixes=('','_v'))
    assert len(j)==6*128 and all(abs(j[x]-j[y]).max()<1e-11 for x,y in [('g9','g9_v'),('detail','g9_detail'),('finest','g93_detail')])
    log['paired_diagnostic_replays']=len(j)
    for f in sorted((D/'fits').glob('fold*/*/trace.csv')):
        t=pd.read_csv(f)
        assert t.step.tolist()==list(range(0,1001,10)) and np.isfinite(t.loss).all()
    assert len(list((D/'fits').glob('fold*/*/trace.csv')))==32
    y=pd.read_csv(T/'alignment_decomposition.csv')
    assert len(y)==24 and y.groupby('arm').size().eq(4).all()
    assert y.relative_difference.max()<1e-5
    log['additional_alignment_fits']=16
    log['max_alignment_replay_error']=y.relative_difference.max()
    q=pd.read_csv(T/'straight_by_run.csv').query('registration=="bf" and region==9.3')
    joined=s.merge(q,on=['arm','step','fold'],validate='one_to_one')
    assert len(joined)==108 and abs(joined.stripe_fit-joined.fine_periodic).max()<1.e-10
    log['max_stripe_score_difference']=abs(joined.stripe_fit-joined.fine_periodic).max()
    print(json.dumps(log,indent=2))
    (T/'verification.json').write_text(json.dumps(log,indent=2))
if __name__=='__main__':check()
