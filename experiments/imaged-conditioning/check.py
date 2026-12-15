"""Internal consistency checks using the saved small Gram matrices."""
from summarize import *
results=[]
for path in sorted((R/'cache').glob('*.npz')):
    u=np.load(path)
    H=u['gram']
    B=project(H)
    err=abs(u['loss'].mean()/float(u['fit_loss'])-1)
    assert err<1e-5
    assert len(u['ring'])==97 and np.array_equal(np.bincount(u['ring']),[1,6,9,0,18,27,36])
    assert np.isfinite(H).all()
    for mat in B.values():
        assert np.all(np.diagonal(mat,axis1=-1,axis2=-2)>=-1e-10)
        assert np.all(np.diagonal(B['fixed']-mat,axis1=-1,axis2=-2)>=-1e-10)
    row={'case':path.stem,'relative_loss':err}
    if 'tags' in u:
        A=B['both'].sum(0);Q=B['fixed'].sum(0)
        def score(a,b,i=0,M=A):return M[(2*a+i):2*b:2,(2*a+i):2*b:2].sum()
        norm=score(0,8,M=Q)
        row['scale_null']=abs(score(0,8))/norm
        row['phase_null']=abs(score(0,8,1,M=Q))/norm
        row['complement_error']=abs(score(0,3)-score(3,8))/score(3,8)
        row['direct_check']=float(u['checks'].max())
        assert max(row['scale_null'],row['phase_null'])<1e-9
        assert row['complement_error']<1e-4 and row['direct_check']<1e-4
    results.append(row)
assert len(results)==12
(R/'tables'/'audit.json').write_text(json.dumps(results,indent=2))
print(pd.DataFrame(results).drop(columns='case').max())
