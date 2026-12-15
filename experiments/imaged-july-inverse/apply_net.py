from pathlib import Path
import json,hashlib,sys,torch,numpy as np
D=Path(__file__).resolve().parent
P=D.parent
J=P/'imaged-july-comparison'
W=P/'imaged-inverse-demo'
sys.path.insert(0,str(W))
from reconstruct import load_model,reconstruct
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
torch.set_num_threads(1)
inpath=J/'inputs/fold0'
meta=json.loads((inpath/'meta.json').read_text())
s=json.loads((W/'split.json').read_text())
assert all(meta[k]==s[k] for k in ('fit','withhold'))
assert len(s['fit'])==97 and len(s['withhold'])==32 and all('imG-03-' not in k for k in s['fit']+s['withhold'])
y=np.load(inpath/'observed.npy',mmap_mode='r')[:97]
assert y.shape==(97,224,224)
h=sha(W/'large_long_10000.pt')
assert h=='02c6c6b4af0d0904d9bdebc303b01b19e1d21d420456f2d1b02d4996d33db460'
net=load_model().requires_grad_(False)
def run(x):
    with torch.inference_mode():
        return net(torch.from_numpy(x)[None])[0].numpy()
v=y.clip(min=0)
a=run(v)
assert a.shape==(896,896) and np.isfinite(a).all()
np.save(D/'network.npy',a)
# The convolutional model also runs on the full July patch. Check identical physical sampling.
sub=reconstruct(v[:,40:184,40:184],net)
err=np.abs(a[184:712,184:712]-sub[24:-24,24:-24])
assert err.max()<2e-5
syn_diff=np.abs(reconstruct(np.load(W/'views.npy'),net)-np.load(P/'imaged-inverse-large/large10.npy'))
assert syn_diff.max()<1e-5
print('channel order identical; center crop max deviation',err.max(),'synthetic',syn_diff.max())
check=dict(sha256=h,negative_fraction=float((y<0).mean()),negative_values=int((y<0).sum()), 
          stack_sha256=hashlib.sha256(y.tobytes()).hexdigest(),crop_max_diff=float(err.max()),
          synthetic_max_diff=float(syn_diff.max()),output_min=float(a.min()),output_max=float(a.max()),
          clipped_low=float((a==0).mean()),clipped_high=float((a==1).mean()))
(D/'inference.json').write_text(json.dumps(check,indent=2))
print(check)
