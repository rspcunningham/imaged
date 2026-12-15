"""Repeat the original and direct optimizers initialized with a learned inverse."""
from model import *
from learn import load_net,invert
from fast import Fast
import sys,time
def refine(mode):
    t=time.perf_counter()
    net=load_net()
    amp=invert(net,(y[:97]+.01).sqrt())
    op=Fast()
    if mode=='sa':
        z=torch.logit(amp,eps=1.e-6).requires_grad_()
        optimizer=torch.optim.AdamW([z],lr=.1,weight_decay=0)
    else:assert mode=='dg'
    rows=[]
    for n in range(1001):
        if mode=='sa':
            optimizer.zero_grad(set_to_none=True)
            amp=z.sigmoid()
        a=amp.detach().numpy()
        err,grad=op(a)
        if n in [0,1,5,10,25,50,100,200,500,1000]:
            np.save(D/f'{mode}_{n}.npy',a)
            rec=dict(mode=mode,step=n,loss=err,**scores(amp.detach()),seconds=time.perf_counter()-t)
            rows.append(rec)
            print(mode,n,err,rec['halo'],rec['field_rmse'],rec['seconds'],flush=True)
            write('refine_'+mode,rows)
        if n==1000:break
        if mode=='sa':
            amp.backward(torch.from_numpy(grad))
            optimizer.step()
        else:amp=(amp-(3*G**2)*torch.from_numpy(grad)).clamp_(0.,1.)
if __name__=='__main__':refine(sys.argv[1])
