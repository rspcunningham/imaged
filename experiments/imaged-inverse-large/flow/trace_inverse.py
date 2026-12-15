"""Extract the two branches of the saved inverse model on the held-out synthetic chart."""
from pathlib import Path
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
import torch, numpy as np
from bench import y,truth,load,invert,WHITE
import torch.nn.functional as F
with torch.inference_mode():
    net=load('large10')
    s=(y[:97]+.01).sqrt()
    h=F.pad(s[None],(6,)*4,mode="circular")
    center=(h[:,:1].square()-.01-net.center_bg).clamp_min(0).sqrt()
    base=F.interpolate(center,scale_factor=4,mode='nearest')[0,0,24:-24,24:-24]
    z=(h-net.mu)/net.scale
    for i,layer in enumerate(net.net):
        z=layer(z)
        print(type(layer).__name__,tuple(z.shape))
    delta=z[0,0,24:-24,24:-24]*.12
    pred=(base+delta).clamp(0,1)
    expected=torch.from_numpy(np.load(D.parent/'large10.npy'))
    assert torch.allclose(pred,invert(net,s),atol=1e-6)
    assert torch.allclose(pred,expected,atol=1e-6)
    print('Max absolute difference from stored field',float(abs(pred-expected).max()))
    print('Trainable',sum(p.numel() for p in net.parameters()),'center background',net.center_bg.item())
    out={}
    for key,v in [('base',base),('adjustment',delta),('result',pred),('reference',truth)]:
        crops=torch.stack([v[y0-27:y0+28,492-27:492+28] for y0 in (341,470)])/WHITE
        out[key]=crops.numpy()
        print(key,float(crops.min()),float(crops.max()),crops[:,27,27].tolist())
    np.savez_compressed(D/'chart_components.npz',**out)
