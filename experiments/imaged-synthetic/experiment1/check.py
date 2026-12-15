from pathlib import Path
import numpy as np
import pandas as pd
folder=Path(__file__).resolve().parent/'tables'
def read(k):return pd.read_csv(folder/(k+'.csv'))
s=read('summary')
assert len(s)==3*6*7 and set(s.ring)=={'0','1','2','4','5','6','all'}
assert set(s.step)=={50,200,1000}
full=s[s.ring=='all']
assert (full.leds==97).all() and (full.query('case=="D"').loss==0).all()
assert (full.query('case in ["B","B_local"]').peak_brighten_count==12).all()
assert (full.query('case in ["C","C_local"]').peak_brighten_count==0).all()
q=s[s.ring!='all'].groupby(['step','case'])[['loss','peak_gradient']].sum()
f=full.set_index(['step','case']).sort_index()
np.testing.assert_allclose(q.peak_gradient,f.peak_gradient,atol=2.e-14)
np.testing.assert_allclose(q.loss,f.loss,rtol=2.e-6)
assert read('validation').ring_grad_relerr.max()<3.e-7
assert read('adam').chain_relative_error.max()<2.e-6
d=read('finite_difference')
assert len(d)==15 and (np.sign(d.analytic)==np.sign(d.central_difference)).all()
assert d.error.max()<2e-11
z=read('localization_edges')
assert (z.query('case=="correct_01"').peak_descent<0).all()
assert (z.query('case=="isolate_01"').peak_descent>0).all()
ref=read('intervention_edges')
qp=ref.pivot(index=['step','edge'],columns='arm',values='peak')
assert (qp.loc[50:].baseline>qp.loc[50:].clamp).all()
assert ref.query('arm=="clamp" and step==1000').outward_grid_phase.eq(0).sum()==12
c=read('clamped_train')
assert len(c)==1001 and (c.step==np.arange(1001)).all()
assert np.isfinite(c.loss).all()
print('Verified gradients, finite differences, ring contributions, checkpoints and paired edge comparisons.')
