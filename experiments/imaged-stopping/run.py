"""Four full-batch optimizations. No validation result enters an update."""
import argparse, csv, json, time
from pathlib import Path
import numpy as np
import torch
from fit import data, SCALE
from imaged.core.model import PtychographyModel
from imaged.core.forward import FPMForwardModel
from imaged.core.pupil import pupil_cutoff_cyc_per_px_from_optics

HERE=Path(__file__).resolve().parent
STEPS=[0,1,2,3,5,8,10,15,20,25,30,40,50,60,75,90,100,125,150,175,200]+list(range(225,1001,25))

def partition(held):
    # Interleaved halves of the 32 withheld views. Alternate which half
    # gets the odd extra LED on rings 2 and 5. Split within each fold.
    sets=[[],[]]
    for ring in (1,2,4,5,6):
        subset=[name for name in held if int(name[4:6])==ring]
        for j,name in enumerate(subset):
            sets[(j+int(ring==2))%2].append(name)
    assert all(len(s)==16 for s in sets) and sorted(sets[0]+sets[1])==sorted(held)
    return dict(A=sets[0],B=sets[1])

def run(args,split):
    fold=split['fold']
    out=args.out/f'fold{fold}'
    out.mkdir(parents=True,exist_ok=True)
    study,held,scale=data(args.study,split)
    train=study.captures[None]
    assert train.shape==(1,97,224,224) and held.captures.shape==(32,224,224)
    assert [str(c.filename) for c in study.capture_metadata]==split['fit']
    assert [str(c.filename) for c in held.capture_metadata]==split['withhold']
    assert split['fit'][0]=='imG-00-00.npy'
    np.save(out/'observed.npy',np.concatenate([train[0].numpy(),held.captures.numpy()]))
    meta=dict(**split,train_scale=scale,center_scale=2800000.,halves=partition(split['withhold']),steps=STEPS)
    assert abs(float(train[0,0].max())*scale-meta['center_scale'])<1
    (out/'meta.json').write_text(json.dumps(meta,indent=2)+'\n')
    m=study.manifest
    cutoff=pupil_cutoff_cyc_per_px_from_optics(numerical_aperture=m.numerical_aperture,
        wavelength_m=study.capture_metadata[0].wavelength,sensor_pixel_size_m=m.sensor_pixel_size,
        magnification=m.magnification,object_to_capture_ratio=SCALE)
    model=PtychographyModel(train,study.illumination_kx,study.illumination_ky,
        object_to_capture_ratio=SCALE,pupil_cutoff_cyc_per_px_init=cutoff,
        pupil_phase_radial_order=3,pupil_amplitude_radial_order=0)
    model.train()
    opt=torch.optim.AdamW([dict(params=list(getattr(model,k).parameters()),name=k,lr=lr)
        for k,lr in [('object',.1),('pupil',.01),('illumination_gains',.1),('backgrounds',.1)]],weight_decay=0.)
    val_fw=FPMForwardModel(model.window,held.illumination_kx/SCALE,held.illumination_ky/SCALE)
    st=time.monotonic()
    start=0
    if args.resume and (out/'resume.pt').exists():
        ck=torch.load(out/'resume.pt',weights_only=True)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        start=ck['step']
    else:
        (out/'objective.csv').write_text('step,train_objective\n')
    for step in range(start,STEPS[-1]+1):
        opt.zero_grad(set_to_none=True)
        pred=model(slice(None))
        loss=((torch.sqrt(pred+.01)-torch.sqrt((train+.01).clamp_min(0))).square().sum(dim=(1,2,3))/train.numel()).sum()
        scalar=float(loss.detach())
        assert np.isfinite(scalar)
        with (out/'objective.csv').open('a') as f:
            f.write(f'{step},{scalar}\n')
        if step in STEPS:
            with torch.no_grad():
                obj=model.object()
                pupil=model.pupil()
                raw=[]
                for fw in [model.forward_model,val_fw]:
                    spectra=fw.windowed_spectra(obj,slice(None))
                    raw.append(fw.capture_intensity(pupil[:,None]*spectra)[0].numpy())
                g=model.illumination_gains().numpy()
                b=model.backgrounds.incoherent_intensity().numpy()
                assert np.allclose(pred[0].detach().numpy(),raw[0]*g[:,None,None]+b[:,None,None],atol=1e-6)
                dest=out/f'step{step:04d}'
                dest.mkdir(exist_ok=True)
                np.save(dest/'raw.npy',np.concatenate(raw))
                np.savez(dest/'fit.npz',object=obj[0].numpy(),pupil=pupil[0].numpy(),gains=g,offsets=b,
                         cutoff=model.pupil.pupil_cutoff_cyc_per_px.numpy(),train_loss=scalar)
                if step%200==0:
                    tmp=out/'new.pt'
                    torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step),tmp)
                    tmp.replace(out/'resume.pt')
                (dest/'ready').touch()
                print(f'{fold} {step} {scalar:.9g} {time.monotonic()-st:.2f}',flush=True)
        if step==STEPS[-1]:break
        loss.backward()
        opt.step()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('study',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--folds',nargs='+',type=int,default=range(4))
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    for k in a.folds:
        run(a,json.loads((HERE/'splits.json').read_text())['folds'][k])
