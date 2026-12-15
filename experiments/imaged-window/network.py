"""One pass from 97 ordered exposures. A common unlearned centre skip is used throughout."""
import torch,ctypes,math,os
from torch import nn
from torch.nn import functional as F
from pathlib import Path

# (patch edge, representation width, number of features split across 8 attention heads, sliding)
SPEC={'base':(2,64,64,False),'wide':(2,388,392,False),'slide':(2,64,64,True),
      'both':(2,388,392,True),'pixel':(1,97,104,True)}
HERE=Path(__file__).resolve().parent
lib=None
if (HERE/'attention.so').exists() and not os.environ.get('NATIVE_TORCH'):
    lib=ctypes.CDLL(str(HERE/'attention.so')).apply
    lib.argtypes=[ctypes.c_int]*9+[ctypes.c_void_p]*7
    lib.restype=ctypes.c_int
def call(n,anchor,x,bias,p,y,grad=None,dx=None,db=None):
    b,h,w,_,a,d=x.shape
    args=(x,bias,p,y,grad,dx,db)
    assert all(t is None or (t.device.type=='cpu' and t.dtype==torch.float32 and t.is_contiguous()) for t in args)
    if lib(n,a,d,b,h,w,anchor,min(b,torch.get_num_threads()),int(grad is not None),
           *[t.data_ptr() if t is not None else None for t in args]):raise ValueError((n,a,d))
class Sliding(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,bias,n,anchor):
        b,h,w,_,a,d=x.shape
        p=x.new_empty(b,h-n+1,w-n+1,a,n*n)
        y=x.new_empty(b,h-n+1,w-n+1,a,d)
        call(n,anchor,x,bias,p,y)
        ctx.save_for_backward(x,bias,p,y)
        ctx.n,ctx.anchor=n,anchor
        return y
    @staticmethod
    def backward(ctx,grad):
        x,bias,p,y=ctx.saved_tensors
        dx=torch.zeros_like(x);db=x.new_zeros((x.shape[0],*bias.shape))
        call(ctx.n,ctx.anchor,x,bias,p,y,grad.contiguous(),dx,db)
        return dx,db.sum(0),None,None
def reference(x,bias,n,anchor):
    b,h,w,_,a,d=x.shape
    q,k,v=x.unbind(3)
    hh,ww=h-n+1,w-n+1
    q=q[:,anchor:anchor+hh,anchor:anchor+ww]
    def get(m,t):
        i,j=divmod(t,n)
        return m[:,i:i+hh,j:j+ww]
    logits=torch.stack([(q*get(k,t)).sum(-1)*d**-.5 for t in range(n*n)],-1)+bias
    weights=logits.softmax(-1)
    return sum(w.unsqueeze(-1)*get(v,t) for t,w in enumerate(weights.unbind(-1)))
class Block(nn.Module):
    def __init__(self,width,inner,n,level,slide):
        super().__init__()
        self.norm1=nn.LayerNorm(width)
        self.qkv=nn.Linear(width,3*inner)
        self.out=nn.Linear(inner,width)
        self.norm2=nn.LayerNorm(width)
        self.mlp=nn.Sequential(nn.Linear(width,3*width),nn.GELU(),nn.Linear(3*width,width))
        self.inner=inner;self.attn_slide=slide;self.n=n;self.level=level
        self.anchor=(n-1+level)//2
        self.shift=2*level
        if not slide:
            y,x=torch.meshgrid(torch.arange(4),torch.arange(4),indexing='ij')
            xy=torch.stack((y.flatten(),x.flatten()))
            dy,dx=xy[:,:,None]-xy[:,None,:]
            self.register_buffer('rel',(dy+3)*7+(dx+3))
        delta=(torch.arange(n)-self.anchor).float() if slide else torch.arange(-3,4).float()
        if n==7:delta=delta*.5
        dist=delta[:,None].square()+delta[None,:].square()
        self.bias=nn.Parameter(-torch.linspace(.2,1.4,8)[:,None]*dist.flatten())
    def forward(self,x):
        b,h,w,c=x.shape
        a=self.norm1(x)
        if self.attn_slide:
            n,r=self.n,self.anchor
            qkv=self.qkv(a).view(b,h,w,3,8,self.inner//8)
            fn=Sliding.apply if lib is not None else reference
            mix=fn(qkv,self.bias,n,r).flatten(-2)
            x=x[:,r:r+h-n+1,r:r+w-n+1]
        else:
            s=self.shift
            a=F.pad(a,(0,0,s,(-w-s)%4,s,(-h-s)%4))
            _,H,W,_=a.shape
            a=a.view(b,H//4,4,W//4,4,c).transpose(2,3).reshape(-1,16,c)
            q,k,v=self.qkv(a).view(-1,16,3,8,self.inner//8).permute(2,0,3,1,4)
            logits=(q@k.transpose(-2,-1))*(q.shape[-1]**-.5)
            a=(logits+self.bias[:,self.rel]).softmax(-1)@v
            a=a.transpose(1,2).reshape(b,H//4,W//4,4,4,self.inner)
            mix=a.transpose(2,3).reshape(b,H,W,self.inner)[:,s:s+h,s:s+w]
            if self.level==1: # No downstream output needs these border queries.
                mix=mix[:,3:-3,3:-3];x=x[:,3:-3,3:-3]
        x=x+self.out(mix)
        return x+self.mlp(self.norm2(x))
class Network(nn.Module):
    def __init__(self,key):
        super().__init__()
        p,c,inner,slide=SPEC[key];self.p=p
        self.register_buffer('mu',torch.zeros(1,97,1,1))
        self.register_buffer('scale',torch.ones(1,97,1,1))
        self.register_buffer('center_bg',torch.tensor(.03))
        self.embed=nn.Identity() if p*p*97==c else nn.Linear(p*p*97,c)
        self.blocks=nn.Sequential(*[Block(c,inner,4 if p==2 else 7,i,slide) for i in range(2)])
        self.head=nn.Sequential(nn.LayerNorm(c),nn.Linear(c,(4*p)**2))
    def forward(self,s):
        # Always evaluate only the central pixels after the 6 pixel context.
        b,leds,h,w=s.shape;p=self.p
        assert h%p==w%p==0 and leds==97 and min(h,w)>12
        base=(s[:,0,6:-6,6:-6].square()-.01-self.center_bg).clamp_min(0).sqrt()
        x=((s-self.mu)/self.scale).permute(0,2,3,1)
        x=x.reshape(b,h//p,p,w//p,p,leds).transpose(2,3).reshape(b,h//p,w//p,-1)
        res=self.head(self.blocks(self.embed(x)))
        res=res.view(b,(h-12)//p,(w-12)//p,p*4,p*4).transpose(2,3).reshape(b,(h-12)*4,(w-12)*4)
        return F.interpolate(base[:,None],scale_factor=4,mode='nearest')[:,0]+.12*res
    @torch.inference_mode()
    def predict(self,views):
        s=F.pad((views+.01).sqrt(),(6,)*4,mode='circular')
        return self(s).clamp(0,1).contiguous()
def load(key):
    net=Network(key)
    net.load_state_dict(torch.load(HERE/key/'weights.pt',weights_only=True,map_location='cpu'))
    return net.eval().requires_grad_(False)
