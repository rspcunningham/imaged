"""Check noiseless truth and a direct double-precision full-grid forward simulation."""
from run import *
from imaged.core.synthetic import synthesize_captures

@torch.no_grad()
def validate():
    data=load_data(HERE/'measurement.npz')
    a,p,meta=build()
    z=torch.from_numpy(a)*torch.exp(1j*torch.from_numpy(p))
    model,_=setup(data,'F',init_truth=True)
    y=data['observed']
    fw=optics(model.window)
    pupil=model.pupil()
    pred_train=model(slice(None))
    _,err=test_loss(model.object(),pupil,fw,data)
    train_err=float(mse(pred_train,y[:97][None]))
    test_err=float(err.mean())
    assert max(train_err,test_err)<1.e-12
    off=data['offsets'][:,None,None]
    gains=data['gains'][:,None,None]
    ref=(y-off)/gains
    actual=torch.cat([project(model.forward_model,z[None],pupil),project(fw,z[None],pupil)],dim=1)[0]
    rel=(actual*gains+off-y).norm()/y.norm()
    assert rel<2.e-7
    torch.set_default_dtype(torch.float64)
    h=model.window.half_width
    idx=torch.cat([torch.arange(h),torch.arange(-h,0)])
    full=torch.zeros((G,G),dtype=torch.complex128)
    full[idx[:,None],idx[None,:]]=pupil[0].to(torch.complex128)
    diffs=[]; rawdiff=[]
    for start in range(0,129,6):
        sl=slice(start,start+6)
        v=synthesize_captures(z.to(torch.complex128),full,KX[sl].double(),KY[sl].double(),R)
        diffs.extend(((v*gains[sl]+off[sl]-y[sl]).norm(dim=(1,2))/y[sl].norm(dim=(1,2))).tolist())
        rawdiff.extend(((v-actual[sl]).norm(dim=(1,2))/v.norm(dim=(1,2))).tolist())
    torch.set_default_dtype(torch.float32)
    assert max(diffs)<1e-4 and max(rawdiff)<1e-4
    q=dict(views=len(diffs),exact_field_relative_l2=rel.item(),truth_reparameterized_train_mse=train_err,
           truth_reparameterized_test_mse=test_err,full_grid_max_view_relative_l2=max(diffs),raw_max_view_relative_l2=max(rawdiff))
    (HERE/'tables'/'validation.json').write_text(json.dumps(q,indent=2)+'\n')
    with (HERE/'tables'/'forward_check.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['filename','relative_l2','optical_relative_l2'])
        w.writerows(zip(NAMES,diffs,rawdiff,strict=True))
    print(json.dumps(q,indent=2))
if __name__=='__main__':validate()
