from sets import *
from fit_sets import KEYS
import json
torch.set_num_threads(1)
torch.manual_seed(991)
b=2
x=torch.randn(b,12,13,3,4,16,requires_grad=True)
bias=torch.randn(4,25,requires_grad=True)
if network.lib:
    y=network.Sliding.apply(x,bias,5,2)
    ref=network.reference(x,bias,5,2)
    dy=torch.randn_like(y)
    pairs=[(y,ref)]+list(zip(torch.autograd.grad(y,(x,bias),dy),torch.autograd.grad(ref,(x,bias),dy)))
    for a,b in pairs:
        print('sliding numerical check',float((a-b).detach().abs().max()))
        torch.testing.assert_close(a,b,rtol=.0001,atol=2e-5)
z=np.load(P/'imaged-synthetic/truth.npz')
a,p=z['amplitude'],z['phase']
assert np.array_equal(a,np.load(P/'imaged-inverse-demo/target.npy'))
t0=torch.from_numpy(np.load(P/'imaged-inverse-demo/views.npy'))
test=simulate(a,p,*setup(999,'nominal'))
print('max nominal view error',float((t0-test).abs().max()))
torch.testing.assert_close(test,t0,atol=3.e-6,rtol=1.e-5)
assert np.allclose(K0.T.numpy(),np.load(P/'imaged-july-comparison/inputs/fold0/kxy.npy')[:,:97])
assert json.loads((P/'imaged-july-comparison/inputs/fold0/meta.json').read_text())['fit']==json.loads((P/'imaged-inverse-demo/split.json').read_text())['fit']
print('verified kxy and slot identities')
for name in KEYS:
    net=Continuous(name).eval()
    perm=torch.randperm(97)
    k=K0[None]
    x=t0[None,:,:51,:43]
    y=net.predict(x,k)
    y2=net.predict(x[:,perm],k[:,perm])
    z=net.predict(torch.roll(x,(1,3),(2,3)),k)
    print(name,'permutation',float((y-y2).abs().max()),'translation',float((y-torch.roll(z,(-4,-12),(1,2))).abs().max()))
    torch.testing.assert_close(y,y2,atol=1.e-5,rtol=1.e-5)
    torch.testing.assert_close(y,torch.roll(z,(-4,-12),(1,2)),atol=1.e-5,rtol=1.e-5)
