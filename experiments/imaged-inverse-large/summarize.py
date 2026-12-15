"""Cross-check saved outputs and combine the numerical results for inspection."""
from pathlib import Path
import numpy as np,pandas as pd,json,hashlib
D=Path(__file__).resolve().parent
P=D.parent/'imaged-inverse'
S=D.parent/'imaged-synthetic'
def read(n):
    return pd.read_csv(D/(n+'.csv'))
nets=['pilot','subset2','large2','pilot10','large10']
main=[n for n in nets if n!='subset2']
all_methods=['truth']+nets+['original','smooth','pilotgd','pilot10gd','large10gd']
def stack(stem,names,number,out=None):
    z=pd.concat([read(stem+'_'+nm) for nm in names],ignore_index=True)
    assert np.isfinite(z.select_dtypes('number')).all().all() and z.groupby('method').size().eq(number).all() and set(z.method)==set(names)
    z.to_csv(D/((out or stem)+'.csv'),index=False)
    return z
def verify_inputs():
    split=json.loads((S/'split.json').read_text())
    keys=split['fit']+split['withhold']
    assert len(split['fit'])==97 and len(set(keys))==129 and all(int(x[4:6])!=3 for x in keys)
    m=read('manifest')
    assert len(m)==m.sha256.nunique()==2048 and (m.family.value_counts()==256).all() and m.family.nunique()==8
    t=np.load(S/'truth.npz')
    key=hashlib.sha256(t['amplitude'].tobytes()+t['phase'].tobytes()).hexdigest()
    assert key not in set(m.sha256)
    print('Mean RMSE from low precision storage',m.signal_storage_rmse.mean())
    for name,sz,n in [('subset_short',80,2000),('large_short',2048,2000),('pilot_long',80,10000),('large_long',2048,10000)]:
        freq=np.loadtxt(D/(name+'_counts.csv'),dtype=int)
        assert (freq>0).all() and len(freq)==sz and freq.sum()==n*10
        tab=read(name)
        assert tab.step.iat[-1]==n and tab.scenes_seen.iat[-1]==sz and np.isfinite(tab.loss_rmse).all()
        print(name,'patch counts per scene',freq.min(),freq.mean(),freq.max())
    general=read('independent_scenes')
    assert general.sha256.nunique()==64 and set(general.method)==set(main)
    assert len(general)==64*4 and general.groupby('sha256').method.nunique().eq(4).all()
    assert not (set(general.sha256) & (set(m.sha256)|{key})) and general.groupby('family').sha256.nunique().eq(8).all()
    regions=read('independent_regions')
    np.testing.assert_allclose(general.rmse,regions.rmse,atol=1.e-6)
    assert (general['index']==regions['index']).all() and (general.method==regions.method).all()
    q=regions.groupby('method')[['rmse','interior','border']].mean()
    q.to_csv(D/'independent_region_summary.csv')
    print(q.round(5).to_string())
    means=general.groupby(['family','method']).rmse.mean().unstack()[main]
    means.loc['overall']=general.groupby('method').rmse.mean()
    means.to_csv(D/'independent_summary.csv')
    print(means.round(5).to_string())
    paired=general.pivot(index='index',columns='method',values='rmse')
    print('Better than 80 at 2k and 10k, of 64',int((paired.large2<paired.pilot).sum()),int((paired.large10<paired.pilot10).sum()))
def verify_results():
    s=stack('score',all_methods,1,'scores').set_index('method')
    m=stack('bars',all_methods,6)
    stack('edges',all_methods,46*20)
    stack('deleted',nets,6)
    stack('rimcheck',nets,1)
    h=stack('placement',nets,16)
    assert len(h.drop_duplicates(['method','dx','dy']))==16*len(nets)
    z=h.groupby('method').agg(halo_min=('halo','min'),halo_mean=('halo','mean'),halo_max=('halo','max'),rim_mean=('planted','mean'),bar_rmse=('finest_rmse','mean'),gaps_of_64=('finest_passes','sum'),strong_of_64=('finest_strong','sum'),worst_margin=('finest_margin','min'))
    z.to_csv(D/'placement_summary.csv')
    p=h[(h.dx==0)&(h.dy==0)].set_index('method')
    for k in ['halo','planted','field_rmse','finest_rmse','finest_passes']:
        np.testing.assert_allclose(p.loc[nets,k],s.loc[nets,k],atol=2.e-5)
    old=pd.read_csv(P/'evaluation.csv').set_index('name')
    base={'pilot':'cnn','smooth':'smooth_dg_1000','original':'original_1000','pilotgd':'cnn_dg_1000'}
    for k in ['halo','field_rmse','planted','bar_intensity_rmse']:
        np.testing.assert_allclose(s.loc[list(base.keys()),k],old.loc[list(base.values()),k],atol=2.e-5)
    assert s.loc['truth','halo']==0 and np.isclose(s.loc['truth','planted'],.18) and s.loc['truth','finest_passes']==4
    for n in ('pilot10','large10'):
        r=read('refine_'+n)
        assert r.step.iat[-1]==1000 and np.max(abs(r.fast/r.replay-1))<.001
        for key in ('field_rmse','halo','planted'):
            np.testing.assert_allclose(r[key].iloc[[0,-1]],s.loc[[n,n+'gd'],key],atol=1.e-5)
    print(s[['halo','planted','field_rmse','fine_rmse','finest_rmse','finest_passes','finest_margin','camera_reserved']].to_string())
    print(z.round(5).to_string())
if __name__=='__main__':
    verify_inputs()
    verify_results()
    print('Passed all checks')
