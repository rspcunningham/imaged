import torch,os,time
import network as m
import direct
torch.set_num_threads(2);torch.manual_seed(1846)
for n,r,d in [(4,1,8),(4,2,8),(7,3,13),(4,1,49),(4,2,49)]:
    x=torch.randn(2,12,10,3,8,d,requires_grad=True)
    bias=torch.randn(8,n*n,requires_grad=True)
    out=m.Sliding.apply(x,bias,n,r)
    truth=m.reference(x,bias,n,r)
    g=torch.randn_like(out)
    items=[(out,truth)]+list(zip(torch.autograd.grad(out,(x,bias),g),torch.autograd.grad(truth,(x,bias),g)))
    print('attention',n,r,d,'max errors',*[float((z-t).abs().detach().max()) for z,t in items])
    for z,t in items:torch.testing.assert_close(z,t,atol=2e-5,rtol=1e-5)
for key in ['base','pixel','slide','both','wide']:
    x=torch.rand(2,97,28,28)
    net=m.Network(key)
    z=net(x)
    assert z.shape==(2,64,64)
    z.mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
    if key=='base':
        ref=direct.Transformer();ref.load_state_dict(net.state_dict())
        torch.testing.assert_close(z,ref(x)[:,0,24:-24,24:-24])
    print(key,sum(p.numel() for p in net.parameters()))
print('ALL CHECKS PASSED')
