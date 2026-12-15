from pathlib import Path
import json,hashlib,torch,numpy as np
import fit
from reconstruct import load_model
torch.set_num_threads(2)
P=Path(__file__).resolve().parent.parent
source=Path('/tmp/iil/20260728-122052-usaf-g9')
src=P/'imaged-july-comparison/inputs/fold0'
meta=json.loads((src/'meta.json').read_text())
modeldir=P/'imaged-inverse-demo'
assert json.loads((modeldir/'split.json').read_text())['fit']==meta['fit']
assert hashlib.sha256((modeldir/'large_long_10000.pt').read_bytes()).hexdigest()=='02c6c6b4af0d0904d9bdebc303b01b19e1d21d420456f2d1b02d4996d33db460'
fit.TOP,fit.LEFT,fit.SIZE=76,396,360
study,_,scale=fit.data(source,meta)
print('scales',meta['train_scale'],scale)
Y=study.captures*float(scale/meta['train_scale'])
kx,ky=np.load(src/'kxy.npy')[:,:97]
assert np.array_equal(kx,study.illumination_kx.numpy()) and np.array_equal(ky,study.illumination_ky.numpy())
print('extrema',Y.min(),Y.max(),Y[0].max())
o=np.load(src/'observed.npy',mmap_mode='r')[:97]
sub=Y[:,173:-1,5:227].numpy()
print('overlap',np.max(abs(sub-o[:,1:187,1:223])))
assert np.allclose(sub,o[:,1:187,1:223],atol=2e-7)
np.save('observations.npy',Y.numpy())
with torch.inference_mode():
 a=load_model().requires_grad_(False)(Y[None].clamp_min(0))[0].numpy()
np.save('network.npy',a)
b=np.load(P/'imaged-july-inverse/network.npy')
err=np.max(abs(a[4*(172+9):4*(360-9),4*(4+9):4*(4+224-9)]-b[36:4*(188-9),36:-36]))
print('network overlap',err)
assert err<2.e-5
