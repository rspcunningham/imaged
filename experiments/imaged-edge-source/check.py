from pathlib import Path
import numpy as np
import pandas as pd
def read(fn):return pd.read_csv('tables/'+fn+'.csv')
d=read('probe')
assert len(d)==4*129*6*3 and not d.duplicated(['fold','step','removed','filename']).any()
assert 3 not in d.ring.unique()
assert d.query("part=='test'").groupby(['step','removed']).filename.nunique().eq(128).all()
assert d.query("part=='test'").calibration_count.eq(8682).all()
assert len(read('training_full'))==97*4*3*5
r=read('refitted_edges')
assert len(r)==128*7+64
for part in ['test','fit']:
    t=d[d.part==part].pivot_table(index='step',columns='removed',values='mean')
    q=read('probe_'+part).pivot(index='step',columns='removed',values='mean')
    np.testing.assert_allclose(100*(t.div(t[0.],axis=0)-1),q,atol=1e-8)
s=read('fold0')
for a,b,i in [('locked','release',400),('replay','locked',200)]:
    p=s[s.step==i].set_index('branch')
    np.testing.assert_allclose(p.loc[a,['overshoot','g9','held']].astype(float),p.loc[b,['overshoot','g9','held']].astype(float))
with np.load('snapshots/locked_200.npz') as first, np.load('snapshots/locked_500.npz') as last:
    np.testing.assert_array_equal(first['gains'][16:],last['gains'][16:])
with np.load('snapshots/locked_400.npz') as a,np.load('snapshots/release_400.npz') as b:
    for k in a.files:np.testing.assert_array_equal(a[k],b[k])
print('Passed the branch, frozen gain, LED exclusion, dose and scoring checks.')
