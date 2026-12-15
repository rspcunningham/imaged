import numpy as np
from pathlib import Path
import json
from plot import D,OUT,white,rect,dx
src=OUT/'imaged-july-comparison/inputs/fold0'
meta=json.loads((src/'meta.json').read_text())
assert len(meta['fit'])==97 and all('-03-' not in k for k in meta['fit'])
assert meta['fit'][0]=='imG-00-00.npy'
raw=np.load(D/'observations.npy',mmap_mode='r')
assert raw.shape==(97,360,360)
a=raw[:,173:359,5:227]
b=np.load(src/'observed.npy',mmap_mode='r')[:97,1:187,1:223]
assert np.array_equal(a,b)
assert np.max(np.abs(np.load(D/'network_gd/0000.npz')['object']-np.load(D/'network.npy')))==0
u=np.sqrt(raw[0].clip(min=0)+1e-8).clip(1.e-6,1-1e-6)
assert np.max(np.abs(np.load(D/'original/0000.npz')['object']-np.repeat(np.repeat(u,4,0),4,1))) < 2e-6
for method in ['network_gd','original']:
    tr=np.genfromtxt(D/method/'trace.csv',delimiter=',',names=True)
    assert np.array_equal(tr['step'],np.arange(1001))
    assert np.isfinite(tr['loss']).all()
    for t in [0,200,500,1000]:
        z=np.load(D/method/f'{t:04d}.npz')
        assert z['object'].shape==(1440,1440) and z['pupil'].shape==(132,132)
        assert z['gains'].shape==(97,) and z['offsets'].shape==(97,)
        assert np.isfinite(z['object']).all()
        assert abs(z['check_loss']/z['train_loss']-1)<1e-4
        assert abs(z['train_loss']-tr[t]['loss'])<1e-12
        print(method,t,'loss',float(z['check_loss']),'comparison error',abs(float(z['check_loss']/z['train_loss']-1)))
print('All camera, input and checkpoint checks passed.')
print('Nominal displayed size in µm', (rect[2]-rect[0])*dx, (rect[3]-rect[1])*dx)
