from engine import *
import time,json
torch.set_num_threads(1)
def test():
    y=torch.from_numpy(np.load(D/'inputs/fold0/observed.npy')[:97])
    eng=Engine(y)
    f=np.load(D.parent/'imaged-july-comparison/results/fold0/SN/0200.npz')
    base=[torch.from_numpy(f[key]).requires_grad_() for key in ('object','pupil','gains','offsets')]
    xy=torch.from_numpy(np.load(D.parent/'imaged-july-comparison/inputs/fold0/kxy.npy').T[:97].copy())*N
    for s in [1,4]:
        shifts=xy[:,None,:]+.1331
        if s==4:shifts=shifts+torch.tensor([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])*.693
        values=base+[shifts]
        start=time.perf_counter()
        for i in range(5):ell,gr=eng(values)
        print('time',s,(time.perf_counter()-start)/5,ell,flush=True)
        z,p,g,b=base
        err=loss(y,render(z,p,shifts,20),g,b)
        grad=torch.autograd.grad(err,base)
        print('replay',err.item(),ell/err.item()-1,[(u-v).norm().item()/v.norm().item() for u,v in zip(gr,grad)],flush=True)
        torch.manual_seed(19)
        for i in range(3):
            dd=torch.randn_like(shifts)
            e=.001
            fd=(eng(base+[shifts+dd*e])[0]-eng(base+[shifts-dd*e])[0])/(2*e)
            ana=float((gr[4]*dd).sum())
            print('k derivative',ana,fd,fd/ana,flush=True)
if __name__=='__main__':test()
