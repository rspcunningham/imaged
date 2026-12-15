from tests import *
torch.set_num_threads(1)
@torch.inference_mode()
def sanity():
    n=prior.model('point').eval()
    for angle in ANGLE:
        x,k,t=turn(setup_pair(100000),angle)
        v=(torch.from_numpy(x)[None].expand(2,-1,-1,-1)+.01).sqrt()
        pred=prior.inner(n,v,torch.from_numpy(k)).clamp(0,1).numpy()
        z=prior.compare(pred,t)
        if angle==0:
            ref=next(r for r in csv.DictReader((DIR/'results/frozen.csv').open()) if r['model']=='point')
            assert abs(float(ref['mse'])-z['mse'])<1.e-6
        print('pair',angle,z['mse'])
    with np.load(ch.P/'imaged-synthetic/truth.npz') as t:a,p=t['amplitude'],t['phase']
    for kind,seed in [('aligned',592300),('angles',592300),('disk',592300),('spiral',923900)]:
        k,c,ab,bg=optics(kind,seed)
        y=ch.simulate(a,p,k,c,ab,bg)
        errs=[];delta=[]
        for ax,erase,mid,chip,obj,detail in ch.fine_rois():
            ref=recon(n,y[(slice(None),)+chip].contiguous(),k)
            after=a.copy();after[erase]=.55
            changed=ch.simulate(after,p,k,c,ab,bg)
            z=recon(n,changed[(slice(None),)+chip].contiguous(),k)
            errs.append(feature_error(ref[detail],a[obj][detail]))
            delta.append(float(((z[mid[obj]]/.55)**2).mean()-((ref[mid[obj]]/.55)**2).mean()))
        if kind in ['aligned','spiral']:
            rec=next(r for r in csv.DictReader((DIR/'results/per_setup.csv').open()) if r['model']=='point' and int(r['seed'])==seed)
            assert abs(float(rec['finest_intensity_rmse'])-np.mean(errs))<1.e-5
            if 'delta' in rec:assert abs(float(rec['delta'])-np.mean(delta))<1.e-5
        print(kind,np.mean(errs),np.mean(delta))
    print('preflight passed')
if __name__=='__main__':sanity()
