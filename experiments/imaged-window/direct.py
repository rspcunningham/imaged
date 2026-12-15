"""A single pass from a stack of 97 intensities to 4x field amplitude."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

class Block(nn.Module):
    """Self-attention over 4 x 4 spatial tokens, with relative positional biases."""
    def __init__(self, shift, channels=64, heads=8):
        super().__init__()
        self.shift = shift
        self.heads = heads
        self.norm1 = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels,channels*3)
        self.out = nn.Linear(channels,channels)
        self.norm2 = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(nn.Linear(channels,channels*3),nn.GELU(),
                                 nn.Linear(channels*3,channels))
        y,x = torch.meshgrid(torch.arange(4),torch.arange(4),indexing='ij')
        xy = torch.stack((y.flatten(),x.flatten()))
        dy,dx = xy[:,:,None] - xy[:,None,:]
        self.register_buffer('rel',(dy+3)*7+(dx+3))
        d = (torch.arange(7)-3).float()
        dist = d[:,None]**2 + d[None,:]**2
        self.bias = nn.Parameter(-torch.linspace(.2,1.4,heads)[:,None]*dist.flatten())

    def forward(self,x):
        b,h,w,c = x.shape
        s = self.shift
        # Pad the window grid. There is no wraparound attention across a crop.
        a = F.pad(self.norm1(x),(0,0,s,(-w-s)%4,s,(-h-s)%4))
        _,H,W,_ = a.shape
        a = a.view(b,H//4,4,W//4,4,c).transpose(2,3).reshape(-1,16,c)
        q,k,v = self.qkv(a).view(-1,16,3,self.heads,c//self.heads).permute(2,0,3,1,4)
        logits = (q @ k.transpose(-2,-1)) * (q.shape[-1]**-0.5)
        a = (logits + self.bias[:,self.rel]).softmax(-1) @ v
        a = a.transpose(1,2).reshape(b,H//4,W//4,4,4,c)
        a = a.transpose(2,3).reshape(b,H,W,c)[:,s:s+h,s:s+w]
        x = x + self.out(a)
        return x + self.mlp(self.norm2(x))

class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mu',torch.zeros(1,97,1,1))
        self.register_buffer('scale',torch.ones(1,97,1,1))
        self.register_buffer('center_bg',torch.tensor(.03))
        self.embed = nn.Linear(2*2*97,64)
        self.blocks = nn.Sequential(Block(0),Block(2))
        self.head = nn.Sequential(nn.LayerNorm(64),nn.Linear(64,8*8))

    def forward(self,s):
        """Training input is sqrt(intensity+.01). Match CNN's centre skip exactly."""
        b,leds,h,w = s.shape
        assert h%2 == w%2 == 0 and leds == 97
        base = (s[:,:1].square()-.01-self.center_bg).clamp_min(0).sqrt()
        x = ((s-self.mu)/self.scale).permute(0,2,3,1)
        x = x.reshape(b,h//2,2,w//2,2,leds).transpose(2,3).reshape(b,h//2,w//2,-1)
        res = self.head(self.blocks(self.embed(x)))
        res = res.view(b,h//2,w//2,8,8).transpose(2,3).reshape(b,1,h*4,w*4)
        return F.interpolate(base,scale_factor=4,mode='nearest')+.12*res

    @torch.inference_mode()
    def predict(self,views):
        """Inputs [B,97,H,W] are nonnegative intensities in the original LED order."""
        s = F.pad((views+.01).sqrt(),(6,)*4,mode='circular')
        return self(s)[:,0,24:-24,24:-24].clamp(0,1).contiguous()

def load_model():
    net = Transformer()
    net.load_state_dict(torch.load(Path(__file__).with_name('direct_10000.pt'),
                                   map_location='cpu',weights_only=True))
    return net.eval()
