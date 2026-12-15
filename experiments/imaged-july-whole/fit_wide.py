from pathlib import Path
import sys,os,time,csv,json
import numpy as np,torch
D=Path(__file__).resolve().parent
J=D.parent/'imaged-july-comparison'
sys.path.insert(0,str(J/'vendor/src'))
from model import prepare, fields,Engine,array,exact,G

torch.set_num_threads(2)
def run(name,steps=1000):
    assert name in ['network_gd','original_gd','network_adam','original']
    gd=name.endswith('gd')
    learned=name.startswith('network')
    m,opt,y,_,_=prepare(0,'DN' if gd else 'SN')
    amp=m.object.raw_amplitude
    if learned:
        a=torch.from_numpy(np.load(D/'network.npy'))[None]
        with torch.no_grad():amp.copy_(a if gd else torch.logit(a,eps=1e-6))
    if gd:
        assert opt.param_groups[0]['params'][0] is amp
        # Keep the July solver's other blocks. Amplitude uses projected GD as in the synthetic fit.
        opt.param_groups.pop(0)
    engine=Engine(m.forward_model,y[None,:97])
    start=time.perf_counter()
    out=D/name;out.mkdir(exist_ok=True)
    with (out/'trace.csv').open('w',buffering=1) as f:
        for i in range(steps+1):
            m.zero_grad(set_to_none=True)
            v=fields(m,gd)
            loss,grads=engine(v)
            assert np.isfinite(loss)
            if i==0:
                t=tuple(f.detach().requires_grad_() for f in v)
                ref=exact(m.forward_model,t,y[None,:97])
                real_grad=torch.autograd.grad(ref,t)
                errs=[float((f-g).norm()/g.norm()) for f,g in zip(grads,real_grad)]
                print('relative gradient errors',errs,flush=True)
                assert max(errs)<.001
                del ref,real_grad,t
            if i<steps:torch.autograd.backward(v,grads)
            z,p,g,b=map(array,v)
            q=dict(step=i,loss=loss,gain_min=g.min(),gain_max=g.max(),elapsed=time.perf_counter()-start)
            if i==0: w=csv.DictWriter(f,fieldnames=q.keys()); w.writeheader()
            w.writerow(q)
            if i in [0,200,500,1000] or i==steps:
                with torch.no_grad():
                    e=float(exact(m.forward_model,v,y[None,:97]))
                    assert abs(e/loss-1)<1e-4,(e,loss)
                np.savez(out/'pending.npz',object=z[0],pupil=p[0],gains=g,offsets=b,cutoff=array(m.pupil.pupil_cutoff_cyc_per_px),train_loss=loss,check_loss=e)
                (out/'pending.npz').replace(out/f'{i:04d}.npz')
            if i in (0,1,2,5,10,20,50) or i%50==0:
                print(name,i,'loss %.7f gain %.3f-%.3f elapsed %.1f'%(loss,q['gain_min'],q['gain_max'],q['elapsed']),flush=True)
            if i==steps:break
            opt.step()
            if gd:
                with torch.no_grad():amp.add_(amp.grad,alpha=-3*G*G).clamp_(0,1)
if __name__=='__main__': run(sys.argv[1])
