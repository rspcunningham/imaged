from net import *
from patchgrad import PatchModel
import os,time
torch.set_num_threads(1)
def main():
    ph=Physics(144)
    a,pp=generate(0)
    y=ph.render(torch.from_numpy(a)*torch.exp(1j*torch.from_numpy(pp)))
    z=back(y[None])[0]
    def check(steps):
        fr=spectrum(576)
        t=torch.tensor([steps])
        return degrade_diff(pack(z)[None],t,fr)
    assert (check(0)-pack(z)[None]).abs().max()<2e-6 and check(T).abs().max()==0.
    q=ph.grad(z,y)
    assert (ph.grad(z,y,24)-q).norm()/q.norm()<1.e-4
    m=Corrector().requires_grad_(False)
    t=time.monotonic()
    for k in ['iter','cold']:
        pred=sample(m,k,ph,y,z)
        assert len(pred)==T and all(x.shape==z.shape for x in pred)
        print(k,'OK',time.monotonic()-t)
    print('End-to-end training scene smoke test passed')
main()
