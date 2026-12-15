from pathlib import Path
import csv, json
import numpy as np
import torch
from run import HERE,load_data,make_model,project,optics, G, N
from measure import metrics,WHITE,Y,X,meta
D=Path(__file__).parent
torch.set_num_threads(1)
data=load_data(HERE/'measurement.npz')
obj=np.load(HERE/'truth.npz')
truth=torch.from_numpy(obj['amplitude'])
phase=torch.exp(1j*torch.from_numpy(obj['phase']))
y=data['observed']
pupil=data['pupil'][None]
model=make_model(y[:97][None])
train=model.forward_model
test=optics(model.window)
offset=data['offsets'][:,None,None]
gain=data['gains'][:,None,None]
def render(amp,ph=phase,held=False):
    ops=[(test,97,129)] if held else [(train,0,97)]
    return torch.cat([project(f,(amp*ph)[None],pupil)[0]*gain[i:j]+offset[i:j] for f,i,j in ops])
def measure(amp):
    return torch.cat([render(amp),render(amp,held=True)])
def loss(yhat):
    r=((yhat+.01).sqrt()-(y+.01).sqrt()).square().mean((1,2))
    return r[:97].mean(),r[97:].mean()
def write(name,rows):
    with open(D/(name+'.csv'),'w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def scores(a):
    z=a.detach().numpy()
    m=metrics(z)
    it=(z/WHITE)**2
    i0=(truth.numpy()/WHITE)**2
    def area(b):
        X,Y,m=b['cx'],b['cy'],int(np.ceil(1.35*b['pitch']))
        return np.s_[Y-m:Y+m+1,X-m:X+m+1]
    bars=[area(b) for b in meta['bars'] if b['group']==9]
    return dict(field_rmse=float((a-truth).square().mean().sqrt()),halo=m['halo'],planted=m['planted'],distinction=m['planted']-m['halo'],first_white=m['first'],bar_intensity_rmse=np.mean([np.mean((it[t]-i0[t])**2)**.5 for t in bars]))
