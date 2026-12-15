"""Paired synthetic illumination shifts using the original ImAGeD model at both ends."""
from engine import *
import sys,argparse
from target import build,WHITE_PATCH
CUT=pupil_cutoff_cyc_per_px_from_optics(.15,525e-9,1.12e-6,2.7,4)
split=json.loads((ROOT/'split.json').read_text())
names=split['fit']+split['withhold']
rings=np.array([int(s[4:6]) for s in names])
assert len(names)==len(set(names))==129 and np.array_equal(np.bincount(rings[:97]),[1,6,9,0,18,27,36]) and 3 not in rings
orig=np.load(ROOT/'kxy.npy')
def shifts(h):
    k=orig.copy()
    sel=rings==2
    k[:,sel]*=1.+h*7.4/(224*np.linalg.norm(orig[:,sel],axis=0).mean())
    assert np.array_equal(k[:,~sel],orig[:,~sel]) and (np.linalg.norm(k[:,sel],axis=0)<4*CUT).all()
    return torch.from_numpy(k)
def make(y,k):
    return PtychographyModel(y,k[0,:97],k[1,:97],object_to_capture_ratio=4,
        pupil_cutoff_cyc_per_px_init=CUT,pupil_phase_radial_order=3,pupil_amplitude_radial_order=0)
def testfw(m,k):
    return FPMForwardModel(m.window,k[0,97:]/4,k[1,97:]/4)
def tt(a,p):
    return torch.from_numpy(a)[None]*torch.exp(1j*torch.from_numpy(p)[None])
def group(h):return f'pos{int(round(100*h)):+04d}'
@torch.no_grad()
def gen(h):
    k=shifts(h)
    a,ph,meta=build();z=tt(a,ph)
    m=make(torch.full((1,97,N,N),.3),k)
    b=torch.tensor([.03,.03,.03,0,.004,.002,.0013])[rings]
    pu=m.pupil()
    raw=torch.cat([raw_pred(op,z,pu) for op in (m.forward_model,testfw(m,k))],dim=1)
    y=raw[0]+b[:,None,None]
    assert torch.all(y>0)
    p=ROOT/'data'/(group(h)+'.npz')
    np.savez(p,k=k.numpy(),observed=y.numpy(),offsets=b.numpy(),pupil=pu.numpy()[0],cutoff=CUT)
    print(h,'generation',m.window,round(float(np.linalg.norm(k.numpy()[:,rings==2],axis=0).mean()*224),5),flush=True)
    if h!=0:
        with np.load(ROOT/'data'/(group(0)+'.npz')) as src:
            assert np.array_equal(y.numpy()[rings!=2],src['observed'][rings!=2])
            assert not np.allclose(y.numpy()[rings==2],src['observed'][rings==2])
def fit(h,free,steps=1000):
    with np.load(ROOT/'data'/(group(h)+'.npz')) as d:
        y=torch.from_numpy(d['observed'])[None];k=torch.from_numpy(d['k'])
        b=torch.from_numpy(d['offsets'])[:97]
    name=group(h)+('_free' if free else '_known')
    dst=ROOT/'results'/name;dst.mkdir(exist_ok=True,parents=True)
    m=make(y[:,:97],k);tr=y[:,:97]
    m.pupil.requires_grad_(False);m.backgrounds.requires_grad_(False)
    m.illumination_gains.requires_grad_(free)
    with torch.no_grad():m.backgrounds.raw_backgrounds.copy_(torch.log(torch.expm1(b)))
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.1,weight_decay=0.)
    eng=Engine(m.forward_model,tr)
    vals=fields(m,False)
    assert (vals[-1]-b).abs().max()<1.e-8
    v=[t.detach().requires_grad_() for t in vals]
    loss=exact(m.forward_model,v,tr)
    gr=torch.autograd.grad(loss,v)
    e,g=eng(v)
    rels=[float((a-q).norm()/a.norm()) for a,q in zip(gr,g)]
    print(name,'relative gradient errors',rels,abs(e/float(loss.detach())-1),flush=True)
    assert max(rels)<.001 and abs(e/float(loss.detach())-1)<1e-5
    (dst/'check.json').write_text(json.dumps(dict(relative_gradient_errors=rels,relative_loss_error=abs(e/float(loss.detach())-1)),indent=2))
    t=time.monotonic()
    with (dst/'trace.csv').open('w',buffering=1) as f:
        f.write('step,loss,relative_outer_gain,elapsed\n')
        for i in range(steps+1):
            opt.zero_grad(set_to_none=True)
            vals=fields(m,False)
            ell,grad=eng(vals)
            if i<steps:
                torch.autograd.backward([v for v in vals if v.requires_grad],[g for v,g in zip(vals,grad) if v.requires_grad])
            assert np.isfinite(ell)
            gains=array(vals[2]);ratio=gains[16:].mean()/gains[:16].mean()
            f.write(f'{i},{ell:.12g},{ratio},{time.monotonic()-t:.2f}\n')
            if i in [0,25,50,100,200,400,500,750,1000,steps]:
                print(name,i,ell,ratio,round(time.monotonic()-t,1),flush=True)
                np.savez(dst/'pending.npz',object=array(vals[0])[0],gains=gains,loss=ell)
                (dst/'pending.npz').replace(dst/f'{i:04}.npz')
            if i<steps:opt.step()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gen',type=float,nargs='+');p.add_argument('--fit',type=float)
    p.add_argument('--free',action='store_true');p.add_argument('--steps',type=int,default=1000)
    args=p.parse_args()
    for h in args.gen or []:gen(h)
    if args.fit is not None:fit(args.fit,args.free,args.steps)
