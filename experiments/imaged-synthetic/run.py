"""Noiseless A–F measurement and reconstruction with the pinned ImAGeD solver."""
import argparse,time,json,csv
from pathlib import Path
import numpy as np
import torch
from imaged.core.model import PtychographyModel
from imaged.core.forward import FPMForwardModel
from imaged.core.pupil import pupil_cutoff_cyc_per_px_from_optics
from target import HERE,N,R,G,build,WHITE_PATCH

CUT=pupil_cutoff_cyc_per_px_from_optics(.15,525e-9,1.12e-6,2.7,R)
KEEP=[0,1,5,10,20,25,50,75,100,125,150,175,200]+list(range(225,1001,25))
BIG=[0,50,100,200,400,500,750,1000]
SPLIT=json.loads((HERE/'split.json').read_text())
NAMES=SPLIT['fit']+SPLIT['withhold']
RINGS=np.array([int(n[4:6]) for n in NAMES])
assert len(set(NAMES))==129 and 3 not in RINGS and RINGS[0]==0
assert len(SPLIT['fit'])==97 and len(SPLIT['withhold'])==32
KX,KY=map(torch.from_numpy,np.load(HERE/'kxy.npy'))
assert KX.shape==KY.shape==(129,)
def make_model(train):
    return PtychographyModel(train,KX[:97],KY[:97],object_to_capture_ratio=R,pupil_cutoff_cyc_per_px_init=CUT,
                             pupil_phase_radial_order=3,pupil_amplitude_radial_order=0)
def optics(w,first=97,last=129):
    return FPMForwardModel(w,KX[first:last]/R,KY[first:last]/R)
def project(fw,z,pupil):
    return fw.capture_intensity(fw.windowed_spectra(z,slice(None))*pupil[:,None])
def mse(p,y):
    return ((torch.sqrt(p+.01)-torch.sqrt((y+.01).clamp_min(0))).square().sum(dim=(1,2,3))/y.numel()).sum()
@torch.no_grad()
def generate():
    a,p,meta=build()
    model=make_model(torch.ones((1,97,N,N))*.3)
    pupil=model.pupil()
    z=torch.from_numpy(a)[None]*torch.exp(1j*torch.from_numpy(p)[None])
    g=torch.ones(len(NAMES))
    offsets=torch.tensor([dict.fromkeys([0,1,2],.030).get(r,{4:.004,5:.002,6:.0013}.get(r)) for r in RINGS])
    raw=torch.cat([project(model.forward_model,z,pupil),project(optics(model.window),z,pupil)],dim=1)[0]
    y=raw*g[:,None,None]+offsets[:,None,None]
    assert torch.all(y>0)
    np.savez(HERE/'measurement.npz',observed=y.numpy(),gains=g.numpy(),offsets=offsets.numpy(),pupil=pupil[0].numpy())
    print('Noiseless range',float(y.min()),float(y.max()),'window',model.window)
def load_data(filename):
    with np.load(filename) as k:
        return {key:torch.from_numpy(k[key]) for key in k.files}
def setup(data,arm,init_truth=False):
    train=data['observed'][:97][None]
    model=make_model(train)
    a,p,_=build()
    with torch.no_grad():
        if arm=='A' or init_truth:model.object.phase.copy_(torch.from_numpy(p)[None])
        if init_truth:model.object.raw_amplitude.copy_(torch.logit(torch.from_numpy(a)[None]))
        # The standard solver initializes gains and pupil correctly in this simulation.
        model.illumination_gains.log_gains.copy_(torch.log(data['gains'][:97]))
        if arm not in ['D','F'] or init_truth:
            model.backgrounds.raw_backgrounds.copy_(torch.log(torch.expm1(data['offsets'][:97])))
    model.object.phase.requires_grad_(arm!='A')
    model.illumination_gains.requires_grad_(arm in ['C','F','Couter','Fcal'])
    model.backgrounds.requires_grad_(arm in ['D','F','Fcal'])
    model.pupil.requires_grad_(arm in ['E','F','Fcal'])
    opt=torch.optim.AdamW([dict(name=k,params=[p for p in getattr(model,k).parameters() if p.requires_grad],lr=lr)
        for k,lr in [('object',.1),('pupil',.01),('illumination_gains',.1),('backgrounds',.1)]],weight_decay=0.)
    return model,opt
def test_loss(z,pupil,test,data):
    raw=project(test,z,pupil)[0]
    pred=data['gains'][97:,None,None]*raw+data['offsets'][97:,None,None]
    actual=data['observed'][97:]
    loss=(torch.sqrt(pred+.01)-torch.sqrt(actual+.01)).square().mean((1,2))
    return raw,loss
def run(args,arm):
    data=load_data(args.measurements)
    train=data['observed'][:97][None]
    model,opt=setup(data,arm)
    test=optics(model.window)
    dest=args.dest/arm
    dest.mkdir(exist_ok=True,parents=True)
    state=args.state/arm
    state.mkdir(exist_ok=True,parents=True)
    t0=time.monotonic()
    start=0
    if args.resume:
        ck=torch.load(state/f'{args.resume:04d}.pt',weights_only=True)
        start=args.resume
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
    log=dest/'objective.csv'
    if start==0:log.write_text('step,training_mse\n')
    else:log.write_text('\n'.join(log.read_text().splitlines()[:start+1])+'\n')
    with log.open('a',buffering=1) as f:
        for step in range(start,args.steps+1):
            opt.zero_grad(set_to_none=True)
            pred=model(slice(None))
            loss=mse(pred,train)
            err=float(loss.detach())
            assert np.isfinite(err)
            f.write(f'{step},{err:.12g}\n')
            if step in KEEP:
                with torch.no_grad():
                    z=model.object()
                    pu=model.pupil()
                    g=model.illumination_gains()
                    off=model.backgrounds.incoherent_intensity()
                    raw,losses=test_loss(z,pu,test,data)
                    entry=dict(object=z[0].numpy(),pupil=pu[0].numpy(),gains=g.numpy(),offsets=off.numpy(),
                               cutoff=float(model.pupil.pupil_cutoff_cyc_per_px[0]),train=err,held=losses.numpy())
                    if step in BIG:
                        torch.save(dict(step=step,arm=arm,model=model.state_dict(),optimizer=opt.state_dict()),state/f'{step:04d}.pt')
                        np.save(state/f'pred{step:04d}.npy',raw.numpy())
                    destfile=dest/f'{step:04d}.npz'
                    tmp=dest/'current.npz'
                    np.savez(tmp,**entry)
                    tmp.replace(destfile)
                    if step in BIG or step%100==0:
                        print(arm,step,f'{err:.6g}',f'{float(losses.mean()):.6g}',f'{time.monotonic()-t0:.2f}',flush=True)
            if step==args.steps:break
            loss.backward()
            if arm=='Couter':model.illumination_gains.log_gains.grad[RINGS[:97]<4]=0
            opt.step()
    (dest/'done').touch()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--generate',action='store_true')
    p.add_argument('--arms',nargs='+',default=[])
    p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--resume',type=int,default=0)
    p.add_argument('--measurements',type=Path,default=HERE/'measurement.npz')
    p.add_argument('--dest',type=Path,default=HERE/'fits')
    p.add_argument('--state',type=Path,default=HERE/'states')
    args=p.parse_args()
    if args.generate:generate()
    for arm in args.arms:run(args,arm)
