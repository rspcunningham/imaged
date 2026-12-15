"""Continuous encoders. Inputs are uncalibrated intensities and illumination coordinates in cycles/sensor pixel."""
from optics import *
from torch import nn
import torch.nn.functional as F
import network,ctypes,os
if (D/'local.so').exists() and not os.environ.get('NATIVE_TORCH'):
    lib=ctypes.CDLL(str(D/'local.so')).apply
    lib.argtypes=[ctypes.c_int]*9+[ctypes.c_void_p]*7
    lib.restype=ctypes.c_int
    network.lib=lib
else:network.lib=None
class Local(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(64)
        self.qkv=nn.Linear(64,192)
        self.proj=nn.Linear(64,64)
        self.ff=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,192),nn.GELU(),nn.Linear(192,64))
        d=torch.arange(-2,3,dtype=torch.float32).square()
        self.bias=nn.Parameter(-torch.linspace(.06,.75,4)[:,None]*(d[:,None]+d[None,:]).flatten())
    def forward(self,x):
        qkv=self.qkv(self.norm(x)).view(*x.shape[:3],3,4,16)
        op=network.Sliding.apply if network.lib is not None else network.reference
        z=x[:,2:-2,2:-2]+self.proj(op(qkv,self.bias,5,2).flatten(-2))
        return z+self.ff(z)
class Continuous(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        # Matched initialization of shared spatial block and coordinate network.
        self.spatial=nn.Sequential(Local(),Local(),nn.LayerNorm(64),nn.Linear(64,16))
        self.geo=nn.Sequential(nn.Linear(27,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU())
        self.values=nn.Linear(64,64)
        self.coverage=nn.Linear(64,64)
        self.central=nn.Linear(1,64)
        if kind=='nonlinear':
            self.gate=nn.Linear(64,2)
            self.extra=nn.Linear(64,64)
        if kind=='attention':
            # Each of four 8-dimensional learned queries sees keys affine in the observed signal.
            self.keys=nn.Linear(64,16)
            self.query=nn.Parameter(torch.randn(4,8)*.32)
        self.register_buffer('freq',torch.tensor([3.141593,6.283185,12.56637,25.13274]))
    def forward(self,s,k,norm_k=None):
        # s = sqrt(max(measurement,0)+.01)
        b,n,h,w=s.shape
        rad=k.norm(dim=-1,keepdim=True)
        ii=rad[:,:,0].argmin(1)
        ctr=s[torch.arange(b),ii].reshape(b,h*w,1)
        base=(ctr.reshape(b,h,w)[:,4:-4,4:-4].square()-.04).clamp_min(0).sqrt()
        xyz=torch.cat((k,rad),-1)*4
        t=(xyz.unsqueeze(-1)*self.freq).flatten(2)
        f=self.geo(torch.cat((xyz,t.sin(),t.cos()),-1))
        # Smooth radial standardization, common to all three. These constants approximate
        # the old bank's signal ranges. No array slot, inferred gains or test statistics.
        if norm_k is not None:rad=norm_k.norm(dim=-1,keepdim=True) # diagnostic only
        dark=torch.sigmoid((rad-.118)*95)
        mu=(1-dark)*.50+dark*(.109+.03*torch.exp(-((rad-.148)/.064)**2))
        sd=(1-dark)*.15+dark*(.018+.026*torch.exp(-((rad-.14)/.062)**2))
        u=((s.flatten(2)-mu)/sd).transpose(1,2)
        v=self.values(f)
        if self.kind=='linear':
            z=u.bmm(v)
        elif self.kind=='nonlinear':
            a,d=self.gate(f).transpose(1,2).chunk(2,1)
            g=F.silu(u*(1+a)+d)
            z=u.bmm(v)+g.bmm(self.extra(f))
        elif self.kind=='attention':
            k0,k1=self.keys(f).chunk(2,-1)
            bias=F.linear(k0,self.query).transpose(1,2).unsqueeze(2)
            slope=F.linear(k1,self.query).transpose(1,2).unsqueeze(2)
            weights=(bias+slope*u[:,None]).softmax(-1)
            z=((weights*u[:,None])@v.reshape(b,n,4,16).transpose(1,2)).transpose(1,2).reshape(b,h*w,64)*n
        else:raise KeyError(self.kind)
        z=z*(97**.5/n)+self.coverage(f.mean(1))[:,None]+self.central((ctr-.5)/.15)*.32
        r=self.spatial(z.view(b,h,w,64))
        r=r.view(b,h-8,w-8,4,4).transpose(2,3).reshape(b,4*(h-8),4*(w-8))
        return F.interpolate(base[:,None],scale_factor=4,mode='nearest')[:,0]+.12*r
    @torch.no_grad()
    def predict(self,views,k,norm_k=None):
        b,n,h,w=views.shape
        s=F.pad((views.clamp_min(0)+.01).sqrt(),(4,)*4,mode='circular')
        return torch.cat([self(s[:,:,i:i+40],k,norm_k) for i in range(0,h,32)],1).clamp(0,1)
