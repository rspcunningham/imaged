"""Replay ImAGeD, stop the outer gains from changing at 200, release or continue at 400."""
import io,json,time,copy,argparse
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import torch
from imaged.core.model import PtychographyModel
from imaged.core.forward import FPMForwardModel
from imaged.core.pupil import pupil_cutoff_cyc_per_px_from_optics

def run(zipfile,fold,out,mode):
    root=out/f'fold{fold}'
    root.mkdir(parents=True,exist_ok=True)
    with ZipFile(zipfile) as z:
        def read(fn):
            return np.load(io.BytesIO(z.read(f'fold{fold}/'+fn)))
        m=json.loads(z.read(f'fold{fold}/meta.json'))
        train=torch.from_numpy(read('observed.npy')[:97])[None]
        kx,ky=map(torch.from_numpy,read('kxy.npy'))
        refs={k:dict(read(f'step{k:04}/fit.npz')) for k in [0,100,200,400,500]}
    mask=torch.tensor([int(n[4:6])>=4 for n in m['fit']])
    assert len(m['fit'])==97 and int(mask.sum())==81 and m['fit'][0]=='imG-00-00.npy'
    assert not any(n.startswith('imG-03') for n in m['fit']+m['withhold'])
    cutoff=pupil_cutoff_cyc_per_px_from_optics(.15,5.25e-7,1.12e-6,2.7,4)
    model=PtychographyModel(train,kx[:97],ky[:97],object_to_capture_ratio=4,pupil_cutoff_cyc_per_px_init=cutoff,
                     pupil_phase_radial_order=3,pupil_amplitude_radial_order=0)
    model.train()
    opt=torch.optim.AdamW([dict(params=list(getattr(model,k).parameters()),name=k,lr=lr)
        for k,lr in [('object',.1),('pupil',.01),('illumination_gains',.1),('backgrounds',.1)]],weight_decay=0.)
    test_model=FPMForwardModel(model.window,kx[97:]/4,ky[97:]/4)
    param=model.illumination_gains.log_gains
    begin=time.monotonic()
    @torch.no_grad()
    def snapshot(step,tag,loss):
        obj=model.object()
        pupil=model.pupil()
        g=model.illumination_gains()
        rec=dict(object=obj[0].numpy(),pupil=pupil[0].numpy(),gains=g.numpy(),offsets=model.backgrounds.incoherent_intensity().numpy(),
                 cutoff=model.pupil.pupil_cutoff_cyc_per_px.numpy(),train_loss=float(loss))
        if tag=='replay' and step in refs:
            rel=np.linalg.norm(rec['object']-refs[step]['object'])/np.linalg.norm(refs[step]['object'])
            print('agreement',fold,step,float(rel),flush=True)
            assert abs(float(loss)/float(refs[step]['train_loss'])-1)<.0001 and rel<.0001
        dest=root/f'{tag}_{step:04}'
        dest.mkdir(exist_ok=True)
        np.savez(dest/'fit.npz',**rec)
        if step in [200,400,500]:
            x=test_model.capture_intensity(pupil[:,None]*test_model.windowed_spectra(obj,slice(None)))
            np.save(dest/'pred.npy',x[0].numpy())
        print(fold,tag,step,f'{float(loss)*1e3:.7f}',round(float(g[mask].mean()),4),round(time.monotonic()-begin,1),flush=True)
    def advance(start,end,tag,frozen=False):
        initial=param.detach().clone()
        for n in range(start,end+1):
            opt.zero_grad(set_to_none=True)
            pred=model(slice(None))
            loss=((torch.sqrt(pred+.01)-torch.sqrt((train+.01).clamp_min(0))).square().sum(dim=(1,2,3))/train.numel()).sum()
            if n%25==0:snapshot(n,tag,loss.detach())
            if n==end:break
            loss.backward()
            if frozen:param.grad[mask]=0
            opt.step()
            if frozen:
                with torch.no_grad():
                    param[mask]=initial[mask]
    if mode=='replay':
        advance(0,500,'replay')
        return
    if mode=='fork':
        advance(0,200,'replay')
        torch.save(dict(model=model.state_dict(),opt=opt.state_dict()),root/'fork200.pt')
    else:
        st=torch.load(root/'fork200.pt',weights_only=True)
        model.load_state_dict(st['model']);opt.load_state_dict(st['opt'])
    advance(200,400,'locked',True)
    state=copy.deepcopy((model.state_dict(),opt.state_dict()))
    advance(400,500,'locked',True)
    model.load_state_dict(state[0]);opt.load_state_dict(state[1])
    advance(400,500,'release',False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=Path('../imaged-stopping-models.zip'))
    p.add_argument('--fold',type=int,default=0)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mode',choices=['fork','resume','replay'],default='fork')
    a=p.parse_args()
    run(a.source,a.fold,a.out,a.mode)
