"""Joint July reconstruction. Original PyTorch forward pass or a checked FFTW adjoint."""
from pathlib import Path
import numpy as np, torch, time, csv, json, ctypes as ct
from imaged.core.model import PtychographyModel
from imaged.core.forward import FPMForwardModel
from imaged.core.pupil import pupil_cutoff_cyc_per_px_from_optics
ROOT=Path(__file__).resolve().parent
TRAIN=97
G,N=1440,360
STEPS=[0,50,100,200,500,1000]
def prepare(k,tag):
    src=ROOT.parent/'imaged-july-comparison/inputs/fold0'
    y=torch.from_numpy(np.load(ROOT/'observations.npy'))
    meta=json.loads((src/'meta.json').read_text())
    kx,ky=map(torch.from_numpy,np.load(src/'kxy.npy'))
    tr=y[None,:97]
    cut=pupil_cutoff_cyc_per_px_from_optics(.15,525e-9,1.12e-6,2.7,4)
    m=PtychographyModel(tr,kx[:97],ky[:97],object_to_capture_ratio=4,pupil_cutoff_cyc_per_px_init=cut,
            pupil_phase_radial_order=3,pupil_amplitude_radial_order=0)
    raw=m.object.raw_amplitude
    direct=tag[0]=='D'
    if direct:
        with torch.no_grad():raw.copy_(raw.sigmoid())
    groups=[dict(params=[raw],lr=.025 if direct else .1,eps=4e-8 if direct else 1e-8),
            dict(params=[m.object.phase],lr=.1)]
    for key,lr in [('pupil',.01),('illumination_gains',.1),('backgrounds',.1)]:
        groups.append(dict(params=list(getattr(m,key).parameters()),lr=lr))
    opt=torch.optim.AdamW(groups,weight_decay=0.)
    return m,opt,y,kx,ky
def fields(m,direct):
    if direct:
        z=m.object.raw_amplitude*torch.exp(1j*m.object.phase)
    else:z=m.object()
    return z,m.pupil(),m.illumination_gains(),m.backgrounds.incoherent_intensity()
def raw_pred(fw,z,p):
    return fw.capture_intensity(fw.windowed_spectra(z,slice(None))*p[:,None])
def exact(fw,inputs,y):
    z,p,g,b=inputs
    pred=raw_pred(fw,z,p)*g[None,:,None,None]+b[None,:,None,None]
    return ((torch.sqrt(pred+.01)-torch.sqrt((y+.01).clamp_min(0))).square().sum(dim=(1,2,3))/y.numel()).sum()
def array(t):
    return np.ascontiguousarray(t.detach().resolve_conj().cpu().numpy())
class Engine:
    def __init__(self,fw,y):
        self.lib=ct.CDLL(str(ROOT/'fast_core.so'))
        self.lib.prepare.argtypes=[ct.c_void_p]*8;self.lib.prepare.restype=None
        self.lib.evaluate.argtypes=[ct.c_void_p]*8;self.lib.evaluate.restype=ct.c_double
        pre=fw.deapodization[:,None]*fw.deapodization[None,:]
        coeff=fw.phase_y[:,:,None]*fw.phase_x[:,None,:]
        print(fw.weights_x.shape,pre.shape,flush=True)
        assert fw.weights_x.shape==(97,132,270) and pre.shape==(G,G)
        assert fw.weights_x.dtype==torch.float32 and y.shape==(1,97,N,N) and coeff.dtype==torch.complex64
        args=[pre,coeff,fw.pixel_transfer,fw.block_index_x.int(),fw.block_index_y.int(),
              fw.weights_x,fw.weights_y,torch.sqrt((y+.01).clamp_min(0))]
        tensors=list(map(array,args))
        self.lib.prepare(*(v.ctypes.data for v in tensors))
    def __call__(self,inputs):
        v=list(map(array,inputs));out=[np.empty_like(t) for t in v]
        assert [t.shape for t in v]==[(1,G,G),(1,132,132),(97,),(97,)]
        assert [t.dtype for t in v]==[np.complex64,np.complex64,np.float32,np.float32]
        ell=self.lib.evaluate(*(t.ctypes.data for t in v+out))
        return ell,[torch.from_numpy(t) for t in out]
