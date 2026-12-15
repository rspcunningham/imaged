"""Consistency checks. Do not use any of these read-only scores to select a model."""
from quantify import *
def run():
    t=pd.read_csv(D/'scores.csv')
    r=pd.read_csv(D/'held_scores.csv')
    check=pd.read_csv(D/'replay_checks.csv')
    assert len(check)==3 and check.relative_field.max()<.001 and check.absolute_rim_difference.max()<.0001
    assert len(r)==13 and r.baseline_relative_delta.max()<1.e-4
    y=np.load(D/'network.npy')
    assert np.array_equal(np.load(D/'network_gd/0000.npz')['object'].real,y)
    assert np.max(abs(abs(np.load(D/'network_adam/0000.npz')['object'])-y))<2e-6
    net=np.load(D/'network_gd/0000.npz')
    for m in modes:
        row=t.query('method==@m and step==1000').iloc[0]
        tr=pd.read_csv(D/m/'trace.csv')
        assert len(tr)==1001 and np.isfinite(tr.values).all()
        assert abs(tr.halo.iat[-1]-row.halo)<1e-6
        init=np.load(D/m/'0000.npz')
        for field in ('pupil','gains','offsets'): assert np.array_equal(init[field],net[field])
        assert np.count_nonzero(init['object'].imag)==0
        for n in [200,500,1000]:
            z=np.load(D/m/f'{n:04d}.npz')
            assert abs(float(z['check_loss']/z['train_loss'])-1)<1e-4
            assert abs(z['object']).max()<=1.000001
            assert abs(z['object']).max() / np.sqrt(row.white)<2.4
    assert min(t.white)>1/2.4**2
    views=pd.read_csv(D/'held_views.csv')
    assert len(views)==416 and not (views.ring==3).any()
    assert views.groupby(['method','step']).filename.nunique().eq(32).all()
    a=views.query('step==1000 and method=="original"').set_index('filename')
    b=views.query('step==1000 and method=="network_gd"').set_index('filename')
    for score in ['mse','finest']:
        filt=a.ring>3 if score=='finest' else a.ring>0
        q=(b[score]-a[score])[filt]
        print(score,'Network + GD vs original, average relative change',q.mean()/a[score][filt].mean(),
              'count better',int((q<0).sum()),'of',len(q))
    fields=t[t.step.isin([0,200,500,1000])].merge(r,on=['method','step'],validate='one_to_one')
    assert len(fields)==13
    cols='method step halo rim_0 rim_1 rim_2 white white_cv local fine_gaps alternate_gaps fine_x fine_y fine_stripe_fit fine_corr gaps camera_objective all32 finest_detail'.split()
    fields[cols].to_csv(D/'comparison.csv',index=False)
    print(fields[cols].round(6).to_string(index=False))
    print('All consistency checks passed')
if __name__=='__main__':run()
