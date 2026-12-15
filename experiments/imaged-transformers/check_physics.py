from net import *
from patchgrad import PatchModel
import os,csv
torch.set_num_threads(1)
physics=Physics(144)
pm=PatchModel()
cache=np.load(Path(os.getenv('IT_CACHE','/tmp/imaged-transformer-v1'))/'patches.npy',mmap_mode='r')
rows=[]
for i in range(8):
    a,p=generate(i)
    x=torch.from_numpy(a)
    y=physics.render(x*torch.exp(1j*torch.from_numpy(p)))
    c=back(y[None])[0]
    g=physics.grad(c,y).real
    v=c+.4*(x-c)
    true=physics.grad(v,y).real
    rng=np.random.default_rng(45000+i)
    for j in range(6):
        t,l=rng.integers(7,144-7-24+1,2)
        def window(z):return pack(z)[None,:,t:t+24,l:l+24]
        sy=(y[:,t:t+24,l:l+24]+.01).sqrt()[None].contiguous()
        init=window(g)
        stored=torch.from_numpy(cache[i,j].copy()).float()
        assert (init[0]-stored[16:32]).abs().max()<.0001
        assert (window(x)[0]-stored[-16:]).abs().max()<.0003
        assert (window(c)[0]-stored[:16]).abs().max()<.0004
        _,a0=pm.gradient(window(c),sy)
        _,a1=pm.gradient(window(v),sy)
        target=window(true)
        pred=init+a1-a0
        sel=np.s_[:,:,4:-4,4:-4]
        def ss(a):return float(a[sel].square().sum())
        rows.append(dict(i=i,j=j,anchor=ss(init),true=ss(target),change=ss(target-init),discrepancy=ss(pred-target)))
with (D/'local_check.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
print('Relative RMS discrepancy vs. full derivative, vs. gradient change')
for k in ['true','change']:
    print(k,(sum(r['discrepancy'] for r in rows)/sum(r[k] for r in rows))**.5)
print('Pass')
