"""Independent solver checks on frozen networks. The crop inputs are strictly held out of training."""
from settings import *
from infer import write
from render import render
import network, torch, sys, csv, json, numpy as np
sys.path.insert(0,str(DEMO))
from reconstruct import load_model
torch.set_num_threads(3)
with torch.inference_mode():
    models={k:network.load(k) for k in MODELS}
    predict={k:m.predict for k,m in models.items()}
    predict['cnn']=load_model().eval()
    truth=torch.from_numpy(np.load(DEMO/'target.npy'))
    phase=torch.exp(1j*torch.from_numpy(np.load(P/'imaged-synthetic/truth.npz')['phase']))
    y=torch.from_numpy(np.load(DEMO/'views.npy'))
    assert float((render(truth,phase)-y).abs().max())<1e-5
    masks=[];removed={}
    for b in json.loads((DEMO/'chart.json').read_text())['bars']:
        if (b['group'],b['element'])!=(9,3):continue
        ax=b['axis'];u,v=torch.meshgrid(torch.arange(576)-b['cx'],torch.arange(576)-b['cy'],indexing='xy')
        if ax=='Y':u,v=v,u
        p=b['pitch']
        erase=(u.abs()<p/4)&(v.abs()<1.25*p)
        mid=(u.abs()<=p/8)&(v.abs()<=.6*p)
        a=truth.clone()
        assert a[erase].max()<1.e-4
        a[erase]=.55
        removed[ax]=render(a,phase)
        masks.append((ax,mid,b['cx'],b['cy']))
    impl=network.lib
    rows=[]
    for k,m in predict.items():
        orig=m(y[None])[0]
        assert float((orig-torch.from_numpy(np.load(D/k/'syn.npy'))).abs().max())<5e-5
        if k!='cnn':
            # Match the portable, direct formula on actual data for each model.
            sig=(y[None,:,94:122,109:137]+.01).sqrt().contiguous(memory_format=torch.channels_last)
            fast=models[k](sig)
            network.lib=None
            plain=models[k](sig)
            network.lib=impl
            print(k,'PyTorch vs native',float((fast-plain).abs().max()))
            torch.testing.assert_close(fast,plain,rtol=5.e-5,atol=3.e-5)
            assert np.array_equal(np.loadtxt(D/k/'counts.csv'),np.loadtxt(D/'base/counts.csv'))
        for ax,mid,x,y0 in masks:
            post=m(removed[ax][None])[0]
            np.save(D/k/f'deleted_{ax}.npy',post[y0-32:y0+32,x-32:x+32].numpy())
            rows.append(dict(model=k,axis=ax,before=float((orig[mid]/.55).square().mean()),after=float((post[mid]/.55).square().mean())))
    write(D/'deletion.csv',rows)
    print(rows)
