"""Eight-step transformer refiners. State is amplitude on the 4x object grid."""
from common import *
from torch import nn
import math
T=8
class Corrector(nn.Module):
    # 6 by 6 attention neighborhoods at camera spacing. Convolutions cross
    # window boundaries. 16 neighboring amplitude samples are one token.
    def __init__(self,w=32):
        super().__init__()
        self.w=w
        self.context=nn.Sequential(nn.Conv2d(145,48,1),nn.SiLU(),nn.Conv2d(48,w,3,padding=1))
        self.state=nn.Conv2d(48,w,1)
        self.time=nn.Embedding(T+1,w)
        self.local=nn.Sequential(nn.SiLU(),nn.Conv2d(w,w,3,padding=1))
        self.norm=nn.LayerNorm(w)
        self.qkv=nn.Linear(w,3*w)
        self.merge=nn.Linear(w,w)
        self.mlp=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,2*w),nn.GELU(),nn.Linear(2*w,w))
        self.head=nn.Sequential(nn.Conv2d(w,w,3,padding=1),nn.SiLU(),nn.Conv2d(w,16,3,padding=1))
        nn.init.normal_(self.time.weight,std=.07)
    def condition(self,c,g,imag,obs):
        f=torch.cat([(c-.35)*3,(g*400).clamp(-6,6),(imag*750).clamp(-6,6),obs.clamp(-6,6)],1)
        return self.context(f.contiguous(memory_format=torch.channels_last))
    def forward(self,x,c,g,h,t):
        b,d,n,m=h.shape
        r=6
        st=torch.cat([(x-.35)*3,((x-c)*16).clamp(-6,6),(g*400).clamp(-6,6)],1)
        a=h+self.state(st.contiguous(memory_format=torch.channels_last))+self.time(t)[:,:,None,None]
        z=(a+self.local(a)).permute(0,2,3,1)
        z=z.view(b,n//r,r,m//r,r,d).transpose(2,3).reshape(-1,r*r,d)
        q,k,v=self.qkv(self.norm(z)).view(-1,r*r,3,2,d//2).permute(2,0,3,1,4).unbind(0)
        attn=F.scaled_dot_product_attention(q,k,v)
        z=z+self.merge(attn.transpose(1,2).reshape(-1,r*r,d))
        z=z+self.mlp(z)
        z=z.reshape(b,n//r,m//r,r,r,d).transpose(2,3).reshape(b,n,m,d)
        return self.head(z.permute(0,3,1,2))
def spectrum(n):
    # FFT of a Gaussian, evaluated on the object grid.
    f=torch.fft.fftfreq(n)
    return -2*math.pi**2*(f[:,None].square()+f[:n//2+1].square())
def degrade_diff(delta,t,freq):
    # D_t(x|y) = c(y) + B_t(x-c). B_0 = identity, B_8 = 0.
    unpack=F.pixel_shuffle(delta,4)[:,0]
    level=t.reshape(-1,1,1).float()
    filt=torch.exp(freq*(.56*level).square())*(1.-level/T)
    out=torch.fft.irfft2(torch.fft.rfft2(unpack)*filt)
    return F.pixel_unshuffle(out[:,None],4)
def transform(model,mode,x,c,g,h,t):
    p=model(x,c,g,h,t)
    if mode=='iter':
        return (x+.021*p).clamp(0.,1.)
    if mode=='cold':
        return (x+.08*p).clamp(0.,1.)
    raise ValueError(mode)
@torch.no_grad()
def sample(model,mode,physics,y,cnn,progress=False,control=None):
    c=pack(cnn)[None]
    y=y.float()
    norm=(((y.clamp_min(0)+.01).sqrt()-back.mu[0])/back.scale[0])[None]
    chunk=24 if y.size(-1)>144 else 97
    anchor=physics.grad(cnn,y,chunk)
    gx=pack(anchor.real)[None]
    h=model.condition(c,gx,pack(anchor.imag)[None],norm)
    x=c.clone()
    traj=[]
    fr=spectrum(cnn.shape[-1])
    for t in range(T,0,-1):
        if t<T and control!='fixed':
            gx=pack(physics.grad(F.pixel_shuffle(x,4)[0,0],y,chunk).real)[None]
        lev=torch.tensor([t])
        z=transform(model,mode,x,c,gx,h,lev)
        if mode=='iter':
            x=z
        else:
            x=(x-degrade_diff(z-c,lev,fr)+degrade_diff(z-c,lev-1,fr)).clamp(0.,1.)
        a=F.pixel_shuffle(x,4)[0,0].contiguous()
        assert torch.isfinite(a).all()
        traj.append(a)
        if progress:print(mode,T+1-t,'change',float((a-cnn).square().mean().sqrt()),flush=True)
    return traj
back=backbone()
