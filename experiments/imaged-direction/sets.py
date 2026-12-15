"""Keep one stream per illumination through two rounds of alternating attention."""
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
class AlternatingBlock(nn.Module):
    """Spatial self-attention, then light self-attention. Each illumination keeps its own stream."""
    def __init__(self):
        super().__init__()
        self.qkv=nn.Linear(4,12)
        d=torch.arange(-1,2,dtype=torch.float32).square()
        self.bias=nn.Parameter(-.6*(d[:,None]+d[None,:]).reshape(1,-1))
        self.proj=nn.Linear(4,4)
        self.qk=nn.Linear(64,32)
        self.gated_v=nn.Linear(4,5)
        self.mix=nn.Linear(4,4)
    def angular(self,x,f,explicit=False):
        # x = [B, N, H, W, 4]. At each pixel p, every i attends over ALL j.
        # score(i,j,p) = q(k_i)·k(k_j)/4 + log(gate(signal_j,p)).
        # Factorize the computation (not the softmax approximation) to avoid N*N*H*W storage.
        b,n,h,w,_=x.shape
        q,k=self.qk(f).chunk(2,-1)
        logits=(q @ k.transpose(-1,-2))*.25
        source=self.gated_v(x)
        v=source[...,:4]
        gate=.01+source[...,4:].sigmoid()
        if explicit:
            score=logits[:,None,None]+gate[...,0].permute(0,2,3,1).unsqueeze(3).log()
            return (score.softmax(-1)@v.permute(0,2,3,1,4)).permute(0,3,1,2,4)
        pair=logits.softmax(-1)
        num=(pair@(v*gate).reshape(b,n,-1)).view(b,n,h,w,4)
        den=(pair@gate.reshape(b,n,-1)).view(b,n,h,w,1)
        return num/den
    def forward(self,x,f):
        b,n,h,w,c=x.shape
        qkv=self.qkv(x).view(b*n,h,w,3,1,c)
        op=network.Sliding.apply if network.lib is not None else network.reference
        v=op(qkv,self.bias,3,1).reshape(b,n,h-2,w-2,c)
        x=x[:,:,1:-1,1:-1]+.5*F.silu(self.proj(v))
        return x+.5*F.silu(self.mix(self.angular(x,f)))

class Continuous(nn.Module):
    def __init__(self,kind):
        super().__init__()
        assert kind in ('local','point','attention','alt')
        self.kind=kind
        self.spatial=nn.Sequential(Local(),Local(),nn.LayerNorm(64),nn.Linear(64,16))
        self.geo=nn.Sequential(nn.Linear(27,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU())
        self.values=nn.Linear(64,64)
        self.coverage=nn.Linear(64,64)
        self.central=nn.Linear(1,64)
        self.keys=nn.Linear(64,16)
        self.query=nn.Parameter(torch.randn(4,8)*.32)
        self.register_buffer('freq',torch.tensor([3.141593,6.283185,12.56637,25.13274]))
        if kind!='attention':
            self.feature_keys=nn.Linear(64,8)
            self.feature_values=nn.Linear(64,64)
            point=nn.Conv2d(1,4,1)
            self.encoder=point
            if kind=='alt':self.rounds=nn.ModuleList(AlternatingBlock() for _ in range(2))
            if kind=='local':
                # Start as the same pointwise map. Give it 32 trainable off-centre weights.
                self.encoder=nn.Conv2d(1,4,3)
                with torch.no_grad():
                    self.encoder.weight.zero_()
                    self.encoder.weight[:,:,1:2,1:2].copy_(point.weight)
                    self.encoder.bias.copy_(point.bias)
    def forward(self,s,k,norm_k=None,kill_neighbors=False):
        # Both experimental arms take an extra one-pixel margin, cropped from the point arm.
        b,n,h,w=s.shape
        margin=2 if self.kind=='alt' else int(self.kind!='attention')
        h-=2*margin;w-=2*margin
        rad=k.norm(dim=-1,keepdim=True)
        ii=rad[:,:,0].argmin(1)
        ctr=s[torch.arange(b),ii,margin:margin+h,margin:margin+w].reshape(b,h*w,1)
        base=(ctr.reshape(b,h,w)[:,4:-4,4:-4].square()-.04).clamp_min(0).sqrt()
        rnorm=rad if norm_k is None else norm_k.norm(dim=-1,keepdim=True)
        dark=torch.sigmoid((rnorm-.118)*95)
        mu=(1-dark)*.50+dark*(.109+.03*torch.exp(-((rnorm-.148)/.064)**2))
        sd=(1-dark)*.15+dark*(.018+.026*torch.exp(-((rnorm-.14)/.062)**2))
        raw=(s-mu.unsqueeze(-1))/sd.unsqueeze(-1)
        middle=raw[:,:,margin:margin+h,margin:margin+w]
        u=middle.reshape(b,n,h*w)
        xyz=torch.cat((k,rad),-1)*4
        t=(xyz.unsqueeze(-1)*self.freq).flatten(2)
        f=self.geo(torch.cat((xyz,t.sin(),t.cos()),-1))
        if self.kind=='alt':
            x=F.silu(self.encoder(raw.reshape(b*n,1,h+4,w+4))).permute(0,2,3,1).contiguous().view(b,n,h+4,w+4,4)
            for block in self.rounds:
                x=block(x,f)
            features=x.permute(0,4,1,2,3).reshape(b,4,n,h*w)
        elif self.kind!='attention':
            # 4 maps per LED. The same nonlinear filters are reused across all illuminations.
            if self.kind=='point':
                y=self.encoder(middle.reshape(b*n,1,h,w))
            elif kill_neighbors:
                # Diagnostic: replace neighbors by their centre value, preserving the DC response.
                y=F.conv2d(middle.reshape(b*n,1,h,w),self.encoder.weight.sum((2,3),keepdim=True),self.encoder.bias)
            else:
                y=self.encoder(raw.reshape(b*n,1,h+2,w+2))
            features=F.silu(y).view(b,n,4,h*w).permute(0,2,1,3)
        # Keys depend jointly on illumination position, the raw reading and its spatial features.
        def key(x):return F.linear(x,self.query).transpose(1,2).unsqueeze(-1)
        def value(layer):return layer(f).reshape(b,n,4,16).transpose(1,2)
        k0,k1=self.keys(f).chunk(2,-1)
        logits=key(k0)+key(k1)*u[:,None]
        if self.kind!='attention':logits=logits+key(self.feature_keys(f))*features
        weights=logits.transpose(-1,-2).contiguous().softmax(-1).transpose(-1,-2)
        z=value(self.values).transpose(-1,-2)@(weights*u[:,None])
        if self.kind!='attention':
            z=z+value(self.feature_values).transpose(-1,-2)@(weights*features)
        z=z.reshape(b,64,h*w).transpose(1,2)*97**.5
        z=z+self.coverage(f.mean(1))[:,None]+self.central((ctr-.5)/.15)*.32
        r=self.spatial(z.reshape(b,h,w,64))
        r=r.view(b,h-8,w-8,4,4).transpose(2,3).reshape(b,4*(h-8),4*(w-8))
        return F.interpolate(base[:,None],scale_factor=4,mode='nearest')[:,0]+.12*r
    @torch.no_grad()
    def predict(self,views,k,norm_k=None,kill_neighbors=False,tile=32):
        b,n,h,w=views.shape
        pad=6 if self.kind=='alt' else 4+int(self.kind!='attention')
        s=F.pad((views.clamp_min(0)+.01).sqrt(),(pad,)*4,mode='circular')
        return torch.cat([self(s[:,:,i:i+tile+pad*2],k,norm_k,kill_neighbors) for i in range(0,h,tile)],1).clamp(0,1)
