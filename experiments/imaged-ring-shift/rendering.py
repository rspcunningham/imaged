"""Fast predictions for frozen-field edits only. Cross-check against PyTorch before use."""
from fit import *
class Render:
    def __init__(self,m,k,pupil):
        fw=FPMForwardModel(m.window,k[0]/4,k[1]/4)
        self.lib=ct.CDLL(str(ROOT/'predict.so'))
        self.lib.prepare.argtypes=[ct.c_void_p]*8;self.lib.prepare.restype=None
        self.lib.predict.argtypes=[ct.c_void_p]*3;self.lib.predict.restype=None
        self.pu=array(pupil)
        pre=fw.deapodization[:,None]*fw.deapodization[None,:]
        coeff=fw.phase_y[:,:,None]*fw.phase_x[:,None,:]
        args=[pre,coeff,fw.pixel_transfer,fw.block_index_x.int(),fw.block_index_y.int(),fw.weights_x,fw.weights_y]
        tensors=list(map(array,args))
        assert fw.weights_x.shape==(129,70,146) and self.pu.shape==(1,70,70)
        self.lib.prepare(*(v.ctypes.data for v in tensors),None)
    def __call__(self,z):
        obj=np.ascontiguousarray(z,dtype=np.complex64);out=np.empty((129,144,144),dtype=np.float32)
        assert obj.shape==(576,576)
        self.lib.predict(*(v.ctypes.data for v in (obj,self.pu,out)))
        return torch.from_numpy(out)
