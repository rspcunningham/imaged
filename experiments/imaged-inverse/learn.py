"""Map 97 registered single-LED pictures to one 4x finer field amplitude."""
from samples import DATA,ntrain,ntest
from model import *
from torch import nn
import torch.nn.functional as F
import time
seed=1846
class Inverse(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mu',torch.zeros(1,97,1,1))
        self.register_buffer('scale',torch.ones(1,97,1,1))
        self.register_buffer('center_bg',offset[0,0,0].clone())
        self.net=nn.Sequential(nn.Conv2d(97,48,1),nn.SiLU(),
                 *[x for i in range(5) for x in (nn.Conv2d(48,48,3,padding=1),nn.SiLU())],
                 nn.Conv2d(48,16,3,padding=1),nn.PixelShuffle(4))
    def forward(self,s):
        base=(s[:,:1].square()-.01-self.center_bg).clamp_min(0).sqrt()
        res=self.net((s-self.mu)/self.scale)
        return F.interpolate(base,scale_factor=4,mode='nearest')+.12*res
def fetch(index):
    with np.load(DATA/f'{index:03}.npz') as d:return torch.from_numpy(d['signal']),torch.from_numpy(d['a'])
def train_model():
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    t=time.perf_counter()
    samples=[fetch(i) for i in range(ntrain)]
    signals=torch.stack([s for s,a in samples])
    av=signals.mean((0,2,3),keepdim=True)
    sd=signals.std((0,2,3),keepdim=True).clamp_min(1.e-5)
    net=Inverse()
    net.mu.copy_(av);net.scale.copy_(sd)
    del signals
    rng=np.random.default_rng(seed)
    steps=2000;bs=10;size=28;pad=6
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0018,weight_decay=.0001)
    anneal=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=steps,eta_min=.00012)
    rows=[];bucket=[]
    print('params',sum(p.numel() for p in net.parameters()),'elapsed',round(time.perf_counter()-t,3),flush=True)
    for step in range(1,steps+1):
        sig=[];truths=[]
        for m in range(bs):
            s,a=samples[rng.integers(ntrain)]
            y,x=rng.integers(N-size+1,size=2)
            sig.append(s[:,y:y+size,x:x+size])
            truths.append(a[4*(y+pad):4*(y+size-pad),4*(x+pad):4*(x+size-pad)])
        x=torch.stack(sig).to(memory_format=torch.channels_last)
        target=torch.stack(truths)
        estimate=net(x)[:,0,4*pad:-4*pad,4*pad:-4*pad]
        obj=(estimate-target).square().mean()
        optimizer.zero_grad(set_to_none=True)
        obj.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),.15)
        optimizer.step()
        anneal.step()
        bucket.append(obj.item())
        if step%100==0:
            row=dict(step=step,train_amplitude_rmse=np.mean(bucket)**.5,seconds=time.perf_counter()-t)
            print(row,flush=True);rows.append(row);bucket=[]
    write('training',rows)
    torch.save(net.state_dict(),D/'inverse.pt')
@torch.no_grad()
def invert(net,signal):
    s=F.pad(signal[None],(6,)*4,mode='circular')
    return net(s)[0,0,24:-24,24:-24].clamp(0,1).contiguous()
def load_net():
    net=Inverse()
    net.load_state_dict(torch.load(D/'inverse.pt',map_location='cpu',weights_only=True))
    return net.eval()
if __name__=='__main__':train_model()
