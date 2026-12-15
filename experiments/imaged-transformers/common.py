from pathlib import Path
import numpy as np,torch,sys,json,hashlib
import torch.nn.functional as F
D=Path(__file__).resolve().parent
P=D.parent
DEMO=P/'imaged-inverse-demo'
L=P/'imaged-inverse-large'
sys.path[:0]=[str(DEMO),str(L),str(P/'imaged-july-factorial/vendor/src')]
from reconstruct import load_model
from diversity import generate,FAMILIES
from imaged.core.model import PtychographyModel
from imaged.core.pupil import pupil_cutoff_cyc_per_px_from_optics
from imaged.core.forward import FPMForwardModel
split=json.loads((DEMO/'split.json').read_text())
names=split['fit']+split['withhold']
rings=np.array([int(n[4:6]) for n in names])
assert len(set(names))==129 and len(split['fit'])==97 and not (rings==3).any()
kyx=np.load(P/'imaged-synthetic/kxy.npy')
off=torch.tensor([.030 if r<=2 else {4:.004,5:.002,6:.0013}[r] for r in rings])[:,None,None]
cut=pupil_cutoff_cyc_per_px_from_optics(.15,525e-9,1.12e-6,2.7,4)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(DEMO/'large_long_10000.pt')=='02c6c6b4af0d0904d9bdebc303b01b19e1d21d420456f2d1b02d4996d33db460'
def backbone():
    return load_model().requires_grad_(False).eval()
class Physics:
    def __init__(self,n):
        kx,ky=map(torch.from_numpy,kyx)
        model=PtychographyModel(torch.full((1,97,n,n),.3),kx[:97],ky[:97],object_to_capture_ratio=4,pupil_cutoff_cyc_per_px_init=cut,pupil_phase_radial_order=3,pupil_amplitude_radial_order=0)
        self.fw=model.forward_model
        self.pu=model.pupil().detach()
        self.test=FPMForwardModel(model.window,kx[97:]/4,ky[97:]/4)
    def render(self,z,held=False,idx=slice(None)):
        fw=self.test if held else self.fw
        b=off[97:] if held else off[:97]
        return fw.capture_intensity(fw.windowed_spectra(z[None],idx)*self.pu[:,None])[0]+b[idx]
    def grad(self,amp,y,chunk=97):
        with torch.enable_grad():
            z=torch.complex(amp.detach(),torch.zeros_like(amp)).requires_grad_()
            g=torch.zeros_like(z)
            for i in range(0,97,chunk):
                sl=slice(i,min(i+chunk,97))
                yhat=self.render(z,idx=sl)
                err=((yhat+.01).sqrt()-(y[sl]+.01).clamp_min(0).sqrt())
                g+=torch.autograd.grad(err.square().sum()*(16./97),z)[0]
            return g.detach()
def pack(a):
    return F.pixel_unshuffle(a[None,None],4)[0]
