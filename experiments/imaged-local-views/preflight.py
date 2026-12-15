from evaluate import *
torch.set_num_threads(1)
with torch.no_grad():
    models,dig=test_models('quick')
    z=np.load(P/'imaged-inverse-demo/views.npy')
    ref=np.load(P/'imaged-synthetic/truth.npz')['amplitude']
    a,p=chart()
    k,c,ab=setup(592300,'aligned')
    y=simulate(a,p,k,c,ab)
    orig={m:predict(models,m,y,k) for m in ['attention','local','point']}
    r=score(orig['attention'])
    expected=next(i for i in csv.DictReader((D/'prior/charts.csv').open()) if i['model']=='attention' and i['seed']=='592300')
    print('Baseline RMSE',r['finest_intensity_rmse'],float(expected['finest_intensity_rmse']))
    assert abs(r['finest_intensity_rmse']-float(expected['finest_intensity_rmse']))<1.e-5
    for ax,erase,mid,cx,cy in midpoints():
        crop=np.s_[cy//4-13:cy//4+13,cx//4-13:cx//4+13]
        sl=np.s_[crop[0].start*4:crop[0].stop*4,crop[1].start*4:crop[1].stop*4]
        patch=predict(models,'local',y[(slice(None),*crop)],k)
        np.testing.assert_allclose(patch[mid[sl]],orig['local'][mid],atol=.00002)
    print('Stripe windows reproduce the full prediction.')
