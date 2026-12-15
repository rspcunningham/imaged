from sets import *
from time import time
torch.manual_seed(481903)
torch.set_num_threads(4)
model=Continuous('alt')
print('parameter count',sum(x.numel() for x in model.parameters()))
for i in range(2):
    a=model.rounds[i]
    x=torch.randn(2,11,5,5,4,requires_grad=True); f=torch.randn(2,11,64,requires_grad=True)
    y=a.angular(x,f);z=a.angular(x,f,True)
    t=torch.randn_like(y)
    args=[x,f,*a.qk.parameters(),*a.gated_v.parameters()]
    for va,vb in [(y,z)]+list(zip(torch.autograd.grad(y,args,t),torch.autograd.grad(z,args,t))):
        torch.testing.assert_close(va,vb,atol=1e-5,rtol=1.e-4)
    print(i,'explicit check',float((y-z).detach().abs().max()))
x=torch.rand(4,16,24,24)*.16+.12
k=K0[:16][None].repeat(4,1,1)
fn=network.lib
y=model(x,k); tgt=torch.rand_like(y)
def grads(z):
    return torch.autograd.grad(z,tuple(model.parameters()),tgt)
g=grads(y)
network.lib=None
z=model(x,k)
r=grads(z)
network.lib=fn
print('output,grad',float((y-z).detach().abs().max()),max(float((a-b).abs().max()) for a,b in zip(g,r)))
torch.testing.assert_close(y,z,atol=2e-5,rtol=1.e-4)
for a,b in zip(g,r):
    torch.testing.assert_close(a,b,atol=.0003,rtol=.001)
print('checks OK')
a,p=generate(1);v=simulate(a,p,*setup(182001))
inn=(v[:,0:24,0:24]+.01).sqrt()[None].expand(4,-1,-1,-1).contiguous()
for n in [49,97,81]:
    xx=inn[:,:n].contiguous(); k=K0[:n][None].repeat(4,1,1)
    start=time()
    for i in range(12):
        model.zero_grad(set_to_none=True)
        y=model(xx,k)
        y.square().mean().backward()
    print(n, (time()-start)/12)
