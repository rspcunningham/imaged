"""Verify disjoint windows, exposure correction, calibration reliability and constrained runs."""
from cal import *
from paired import pair
import csv
def validate_source():
    d=pd.read_csv(I/'measurements.csv')
    keep=set(d.fname)
    assert len(keep)==129 and set(d.ring)=={0,1,2,4,5,6}
    for k in range(4):
        names,ring,radii=info(k)
        assert set(names)==keep
        a=d.groupby('fname')[['kx','ky']].first().loc[names].values
        err=np.max(abs(np.linalg.norm(a,axis=1)*.525*2.7/1.12-radii))
        print('max shift disagreement',err)
        assert err<1.e-5
    for f in layout().itertuples():
        r=int(round((1.25+.28)*f.pitch/2))
        assert f.x+r<=200 or f.x-r>=312 or f.y+r<=124 or f.y-r>=236
    # Extra information, irrelevant to fitting. Leave each coarse element out in turn.
    ex=pd.read_csv(I/'predictions.csv')
    rows=[]
    for omit in ['5.3','5.4','5.5','6.2','6.4','6.5','6.6']:
        subset=d[~d.feature.str.startswith(omit)]
        _,est=pair(subset,ex)
        for k in range(4):
            rows.append(dict(fold=k,omitted=omit,**{f'gm{j}':est[k][j] for j in (4,5,6)}))
    a=pd.DataFrame(rows)
    a.to_csv(T/'leave_one_pair.csv',index=False)
    print('range on omitting one pair',a.groupby('omitted').mean().round(3).to_string())
    m=pd.read_csv(T/'paired_calibration.csv')
    print('reliable calibration LEDs',m.query('ring>3 and reliable').groupby('ring').relative.agg(['size','min','median','max']).round(3))
    print('site agreement by ring')
    g5,_=pair(d,ex,subset=5)
    g6,_=pair(d,ex,subset=6)
    s=g5.merge(g6,on=['fname','ring'],suffixes=['5','6'])
    s=s.query('ring>3 and reliable5 and reliable6')
    for j,g in s.groupby('ring'):
        print(j,len(g),g.relative5.corr(g.relative6),np.median(abs(g.relative5-g.relative6)))
def validate_runs():
    s=pd.read_csv(T/'object.csv')
    ref=pd.read_csv(J/'tables'/'summary.csv').query('arm=="SN"')
    orig=s[s.arm=='SN'].merge(ref,on=['fold','step'],suffixes=['','_old'])
    assert len(orig)==12
    assert np.allclose(orig.halo,orig.halo_old,atol=2.e-6)
    assert np.allclose(orig.loss,orig.objective)
    led=pd.read_csv(T/'led.csv')
    audit=[]
    for arm,folds in [('paired',range(4)),('geometry',[0]),('rigid',[0])]:
        targets=json.loads((I/f'{arm}.json').read_text())
        for k in folds:
            path=D/'fits'/arm/f'fold{k}'
            assert (path/'done').exists()
            tr=pd.read_csv(path/'trace.csv')
            assert list(tr.step)==list(range(0,1001,5))
            diff=max(np.max(abs(tr[f'gm{j}']/targets[str(k)][str(j)]-1)) for j in [4,5,6])
            assert diff<1.e-5
            for n in (200,500,1000):
                if arm=="rigid":
                    s0=np.load(path/f"{n:04d}.npz")["gains"].astype(float)
                    assert np.allclose(s0/np.exp(np.log(s0[:16]).mean()),targets[str(k)]["relative"],rtol=2.e-6)
                data=json.loads((D/'cache'/f'fold{k}'/arm/f'{n:04d}.json').read_text())
                assert data['relative_difference']<1.e-5
                check=led[(led.arm==arm)&(led.fold==k)&(led.step==n)]
                assert len(check)==32 and set(check.filename)==set(info(k)[0][97:])
                audit.append(dict(**data,max_constraint_error=diff))
    assert len(s)==30 and len(led)==30*32
    assert np.isfinite(s.select_dtypes(include=[np.number]).to_numpy()).all()
    pd.DataFrame(audit).to_csv(T/'validation.csv',index=False)
    print('reprojection and constraint errors',pd.DataFrame(audit)[['relative_difference','max_constraint_error']].max())
if __name__=='__main__':
    validate_source()
    if '--source' not in sys.argv:validate_runs()
