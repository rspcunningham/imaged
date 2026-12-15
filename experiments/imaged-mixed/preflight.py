from evaluate import *
torch.set_num_threads(1)
@torch.inference_mode()
def check():
    d=np.load(DIR/'results/direction-128.npz')
    orig_rows=list(csv.DictReader((DIR/'results/frozen.csv').open()))
    x=(torch.from_numpy(d['intensity'][0])[None].expand(2,-1,-1,-1)+.01).sqrt()
    k=torch.from_numpy(d['kxy'][0])
    a,p=np.load(ch.P/'imaged-synthetic/truth.npz')['amplitude'],np.load(ch.P/'imaged-synthetic/truth.npz')['phase']
    kk,c,ab=ch.camera_setup('aligned',592300)
    y=ch.simulate(a,p,kk,c,ab)
    for name in ('point','alt'):
        net=orig.model(name).eval()
        pred=orig.inner(net,x,k).clamp(0,1).numpy()
        stats=score_twin(pred,d['amplitude'][0])
        before=next(r for r in orig_rows if r['model']==name)
        for key in ('mse','delta_mse','projection','correct'):
            assert abs(stats[key]-float(before[key]))<1e-6
        expect=next(r for r in csv.DictReader((DIR/'results/per_setup.csv').open()) if r['seed']=='592300' and r['model']==name)
        errs=[]
        for ax,erase,mid,chip,obj,detail in ch.fine_rois():
            roi=ch.predict(net,y[(slice(None),)+chip].contiguous(),kk)[detail]
            errs.append(np.mean(((roi.astype('d')/.55)**2-(a[obj][detail].astype('d')/.55)**2)**2)**.5)
        assert abs(np.mean(errs)-float(expect['finest_intensity_rmse']))<1e-5
        print(name,'pair and fine error reproduced',stats['mse'],np.mean(errs))
if __name__=='__main__':check()
