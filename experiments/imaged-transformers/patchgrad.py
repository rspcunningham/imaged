import ctypes as ct
from common import *
class PatchModel:
    def __init__(self):
        dll=ct.CDLL(str(D/'patch_core.so'))
        dll.init.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_float]
        dll.init.restype=None
        dll.grad.argtypes=[ct.c_int]+[ct.c_void_p]*3
        dll.grad.restype=ct.c_double
        assert kyx.shape==(2,129) and kyx.flags.c_contiguous and kyx.dtype==np.float32
        dll.init(kyx.ctypes.data,off.data_ptr(),cut)
        self.dll=dll
    @torch.no_grad()
    def gradient(self,a,y):
        x=F.pixel_shuffle(a,4).contiguous()
        assert tuple(x.shape[1:])==(1,96,96) and y.shape==(len(a),97,24,24)
        assert y.is_contiguous() and x.dtype==y.dtype==torch.float32
        g=torch.empty_like(x)
        val=self.dll.grad(len(x),x.data_ptr(),y.data_ptr(),g.data_ptr())
        return val,F.pixel_unshuffle(g,4)
if __name__=='__main__':
    import time
    sim=PatchModel()
    torch.manual_seed(71)
    x=torch.rand(2,16,24,24)
    y=torch.rand(2,97,24,24)*.4
    l,g=sim.gradient(x,y)
    for d in [g/g.std(),torch.randn_like(g)]:
        dl=(d*g).sum().item()
        for s in [.001,.00025]:
            fd=(sim.gradient(x+d*s,y)[0]-sim.gradient(x-d*s,y)[0])/(2*s)
            print('analytic, finite diff, relative error',dl,fd,abs(dl/fd-1))
        assert abs(dl/fd-1)<.015
    t=time.monotonic()
    for _ in range(50):sim.gradient(x,y)
    print('ms per patch',(time.monotonic()-t)*10)
