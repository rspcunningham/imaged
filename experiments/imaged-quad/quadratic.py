"""Add two deterministic features to the first layer of the coordinate MLP."""
from base import *
import torch
from torch import nn
from sets import Continuous

class Orientation(nn.Module):
    def __init__(self,linear,unsigned=False):
        super().__init__()
        self.linear=linear
        self.extra=nn.Linear(2,64,bias=False)
        nn.init.zeros_(self.extra.weight)
        self.unsigned=unsigned
        self.drop='none'
    def forward(self,features):
        # These two entries are exactly (4 kx, 4 ky) in the source model.
        x,y=features[...,0],features[...,1]
        p=x*x-y*y
        q=2*x*y
        if self.unsigned:q=q.abs()
        if self.drop in ('axis','both'):p=p*0.
        if self.drop in ('cross','both'):q=q*0.
        if self.drop=='invert':q=-q
        return self.linear(features)+self.extra(torch.stack((p,q),-1))

def new(arm):
    net=Continuous('point')
    net.load_state_dict(torch.load(INITIAL,map_location='cpu',weights_only=True))
    if arm in NEW:net.geo[0]=Orientation(net.geo[0],arm=='A')
    return net
def load_arm(a):
    m=new(a)
    if a not in NEW:assert OLD['weights'][a]==sha(path(a))
    m.load_state_dict(torch.load(path(a),map_location='cpu',weights_only=True))
    return m.eval().requires_grad_(False)

def check_model():
    import challenge
    torch.set_num_threads(1)
    x,k,t=challenge.batch([99840,99841])
    base=new('F')
    y=challenge.inner(base,x,k)
    for a in NEW:
        m=new(a)
        u=challenge.inner(m,x,k)
        assert torch.equal(y,u)
        assert sum(v.numel() for v in m.parameters())==105112
        (u-t).square().mean().backward()
        v=m.geo[0].extra.weight.grad
        assert torch.isfinite(v).all() and v.abs().sum(dim=0).min()>0
    # Under one sign flip, the second feature reverses and the first is fixed.
    xy=4*k
    def f(z):
        x,y=z.unbind(-1)
        return torch.stack((x*x-y*y,2*x*y),-1)
    assert torch.equal(f(xy*torch.tensor([1.,-1.])),f(xy)*torch.tensor([1.,-1.]))
    torch.testing.assert_close(f(xy).norm(dim=-1),xy.square().sum(-1))
    print('Verified original predictions, feature identities, size and gradients.')
if __name__=='__main__':check_model()
