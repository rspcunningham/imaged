"""Check the exported tables without requiring the model files."""
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent/'tables'
s=pd.read_csv(root/'summary.csv').set_index('method')
c=pd.read_csv(root/'scores.csv')
o=pd.read_csv(root/'object_metrics.csv')
p=pd.read_csv(root/'probe.csv')
e=pd.read_csv(root/'edge_profiles.csv')
assert len(o)==24 and o.groupby(['fold','method']).size().eq(1).all()
assert len(c)==6*128 and not c.duplicated(['method','filename']).any()
assert set(c.ring)=={1,2,4,5,6}
assert len(p)==6*108*6 and p.relative_check.max()<1e-4
assert not p.duplicated(['method','filename','element','orientation']).any()
assert len(e)==6*4*3*47
assert all(np.isfinite(t.select_dtypes('number').values).all() for t in [s,c,o,p,e])
def match(a,b,rtol=1e-8):
    np.testing.assert_allclose(a.sort_index(),b.sort_index(),rtol=rtol,atol=1e-12)
match(s.all_loss,c.groupby('method').global_loss.mean())
match(s.outer_g9_loss,c[c.ring>=4].groupby('method').g9.mean())
match(s.outer_g9_loss,p.groupby('method').before.mean(),rtol=1.e-4)
match(s.overshoot,e[e.offset.between(0,13)].groupby(['method','fold','edge']).intensity.max().groupby('method').mean()-1)
u=p.groupby('method')[['before','weaken','boost','orthogonal']].mean()
q=pd.read_csv(root/'probe_change.csv').set_index('method')
for k in ['weaken','orthogonal','boost']:match(q[k],100*(u[k]/u.before-1))
print('Passed. 24 reconstructions, 768 held-out scores, 3,888 directional tests.')
early=root/'earlier'
extra=pd.read_csv(early/'summary.csv').iloc[0]
cs=pd.read_csv(early/'scores.csv')
ps=pd.read_csv(early/'probe.csv')
assert len(cs)==128 and len(ps)==648 and ps.relative_check.max()<1e-4
np.testing.assert_allclose(extra.outer_g9_loss,ps.before.mean(),rtol=1.e-4)
np.testing.assert_allclose(extra.all_loss,cs.global_loss.mean())
print('Passed additional 500-step refit checks.')
