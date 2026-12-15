"""Equal-budget check on eight new scenes, no chart. Known phase for both optimizations."""
from model import *
from samples import scene,DATA,ntrain,ntest
from learn import invert,load_net,fetch
import fast
import sys
def smooth(signal):
    # Same smoothing scale. Estimate white as a quantile since these scenes have no known white ROI.
    a=(signal[0].square()-.01).clamp_min(0).sqrt().repeat_interleave(4,0).repeat_interleave(4,1)
    t=torch.arange(-20,21)/5.
    h=torch.exp(-.5*t.square());h=h/h.sum()
    from torch.nn.functional import conv2d,pad
    a=a.clamp_max(torch.quantile(a,.90))
    a=conv2d(pad(a[None,None],(20,)*4,mode='reflect'),h[None,None,None,:])
    return conv2d(a,h[None,None,:,None])[0,0].contiguous()
@torch.no_grad()
def compare(ids):
    net=load_net()
    for i in ids:
        sig,t=fetch(i)
        ref,p=scene(i)
        assert torch.equal(ref,t)
        ph=torch.exp(1j*p)
        y0=render(t,ph)
        assert ((y0+.01).sqrt()-sig).abs().max()<1e-5
        fast.y=y0[None]
        fast.ph=ph[None]
        op=fast.Fast()
        exact,_=op(ref.numpy())
        assert exact<1e-11
        rows=[]
        for label,a in [('smooth',smooth(sig)),('cnn',invert(net,sig))]:
            for n in range(201):
                err,grad=op(a.numpy())
                if n in [0,50,200]:
                    train=float(((render(a,ph)+.01).sqrt()-(y0+.01).sqrt()).square().mean())
                    assert abs(train/err-1)<.001
                    rmse=float((a-t).square().mean().sqrt())
                    row=dict(id=i,start=label,step=n,rmse=rmse,fast_mse=err,train_mse=train)
                    rows.append(row)
                    print(i,label,n,rmse,train,flush=True)
                if n==200:break
                a=(a-3*G**2*torch.from_numpy(grad)).clamp_(0,1)
        write('hold_'+str(i),rows)
if __name__=='__main__':compare([int(i) for i in sys.argv[1:]])
