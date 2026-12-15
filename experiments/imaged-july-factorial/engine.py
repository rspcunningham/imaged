"""Differentiable source positions and incoherent power summation."""
from pathlib import Path
import torch, ctypes as ct, numpy as np
from imaged.core.forward import FPMForwardModel,SpectralWindow
D=Path(__file__).resolve().parent
G=896; N=224; M=97
W=SpectralWindow(G,N,46)
def arr(t):
    return np.ascontiguousarray(t.detach().resolve_conj().cpu().numpy())
class Engine:
    def __init__(self,y):
        self.lib=ct.CDLL(str(D/'fast_core.so'))
        self.lib.prepare.argtypes=[ct.c_void_p]*3;self.lib.prepare.restype=None
        self.lib.evaluate.argtypes=[ct.c_void_p]*10+[ct.c_int];self.lib.evaluate.restype=ct.c_double
        fw=FPMForwardModel(W,torch.zeros(1),torch.zeros(1))
        pre=fw.deapodization[:,None]*fw.deapodization[None,:]
        assert y.shape==(M,N,N)
        tensors=list(map(arr,[pre,fw.pixel_transfer,torch.sqrt((y+.01).clamp_min(0))]))
        self.lib.prepare(*(v.ctypes.data for v in tensors))
    def __call__(self,inputs):
        v=list(map(arr,inputs));out=[np.empty_like(t) for t in v];s=len(v[4][0])
        assert [t.shape for t in v]==[(G,G),(92,92),(M,),(M,),(M,s,2)]
        assert [t.dtype for t in v]==[np.complex64,np.complex64,np.float32,np.float32,np.float32]
        ell=self.lib.evaluate(*(t.ctypes.data for t in v+out),s)
        return ell,[torch.from_numpy(t) for t in out]
def render(obj,pupil,shifts,batch=97):
    vals=[]
    for xy in shifts.split(batch):
        kx,ky=xy.reshape(-1,2).T/G
        fw=FPMForwardModel(W,kx,ky)
        field=fw.windowed_spectra(obj[None],slice(None))*pupil[None,None]
        pred=fw.capture_intensity(field)[0]
        vals.append(pred.view(len(xy),xy.shape[1],N,N).mean(1))
    return torch.cat(vals)
def loss(y,pred,g,b):
    return (torch.sqrt(pred*g[:,None,None]+b[:,None,None]+.01)-torch.sqrt((y+.01).clamp_min(0))).square().mean()
