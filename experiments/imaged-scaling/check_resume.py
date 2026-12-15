"""Minimal integrity checks for RNG matching and the optimizer restart code."""
from pathlib import Path
import numpy as np,torch,tempfile
import fit
torch.set_num_threads(1)
draws=fit.schedule(8192)
draw0=fit.schedule(2048)
assert np.array_equal(draws[:,:,1:],draw0[:,:,1:])
print('Crop locations and order identical across scene bank sizes')
print('Unique scene counts for all conditions',[(n,t,np.unique(z[:t,:,0]).size) for n,z in [(2048,draw0),(8192,draws)] for t in [10000,40000]])
with tempfile.TemporaryDirectory() as t:
    fit.D=Path(t)
    mu=torch.zeros((1,97,1,1));sigma=torch.ones_like(mu)
    a=fit.Train(8192,40000,mu,sigma,draws)
    x=torch.rand((10,97,28,28)).contiguous(memory_format=torch.channels_last);y=torch.rand((10,64,64))
    for _ in range(5):a.step(x,y)
    # Exercise the save branch with nonzero optimizer moments.
    a.t=999
    a.step(x,y);a.logfile.close()
    b=fit.Train(8192,40000,mu,sigma,draws)
    for _ in range(4):
        a.step(x,y);b.step(x,y)
    assert a.t==b.t
    assert all(torch.equal(b.net.state_dict()[k],v) for k,v in a.net.state_dict().items())
    print('Optimizer round trip gives bit-identical updates')
