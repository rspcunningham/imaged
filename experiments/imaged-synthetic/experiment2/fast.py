"""In-process wrapper for the fixed-pupil amplitude derivative. One instance per worker."""
import ctypes as ct, time, json
import numpy as np
from calibrate import fw,g,b,y,pu,ph,P,objective,init,torch,HERE
def arr(t):
    return np.ascontiguousarray(t.detach().resolve_conj().cpu().numpy())
class Fast:
    def __init__(self):
        lib=ct.CDLL(str(P/'fast_core.so'))
        lib.prepare.argtypes=[ct.c_void_p]*10;lib.prepare.restype=None
        lib.evaluate.argtypes=[ct.c_void_p]*2;lib.evaluate.restype=ct.c_double
        self.lib=lib
        pre=ph[0]*fw.deapodization[:,None]*fw.deapodization[None,:]
        coeff=fw.phase_y[:,:,None]*fw.phase_x[:,None,:]*pu
        args=[pre,coeff,fw.pixel_transfer,fw.block_index_x.int(),fw.block_index_y.int(),
             fw.weights_x,fw.weights_y,g,b,torch.sqrt(y+.01)]
        assert coeff.shape==(97,70,70) and fw.weights_x.shape==(97,70,146)
        assert fw.weights_x.dtype==torch.float32 and pre.dtype==torch.complex64 and pre.shape==(576,576)
        for ax in [fw.block_index_x,fw.block_index_y]:
            assert ((ax[:,1:]-ax[:,:-1])%1152==1).all()
        inputs=list(map(arr,args))
        lib.prepare(*(t.ctypes.data for t in inputs))
    def __call__(self,a):
        assert a.shape==(576,576) and a.dtype==np.float32 and a.flags.c_contiguous
        grad=np.empty_like(a)
        mse=self.lib.evaluate(a.ctypes.data,grad.ctypes.data)
        return mse,grad
if __name__=='__main__':
    op=Fast()
    records=[]
    for n in [0,50,200,1000]:
        v=np.abs(np.load(HERE/'fits/A'/f'{n:04d}.npz')['object'])
        t=time.perf_counter()
        loss,grad=op(v)
        elapsed=time.perf_counter()-t
        amp=torch.from_numpy(v)[None].requires_grad_()
        val=objective(amp)
        gr=torch.autograd.grad(val,amp)[0].numpy()[0]
        rec=dict(step=n,reference=float(val.detach()),fast=loss,loss_relerr=abs(loss/float(val.detach())-1),
                 grad_relerr=float(np.linalg.norm(gr-grad)/np.linalg.norm(gr)),fast_seconds=elapsed,torch_seconds=time.perf_counter()-t-elapsed)
        records.append(rec)
        print(rec,flush=True)
        assert rec['loss_relerr']<1.e-4 and rec['grad_relerr']<.005
    (P/'tables'/'backend.json').write_text(json.dumps(records,indent=2))
