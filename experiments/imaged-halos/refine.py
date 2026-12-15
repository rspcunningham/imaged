"""Compare matched object-only refinements, using the saved ImAGeD snapshots."""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import argparse,json,time,csv
import numpy as np
import torch
from imaged.core.forward import FPMForwardModel,SpectralWindow

def load(z,f,k):
    with z.open(f'fold{f}/'+k) as src:return np.load(src)

def run(z,fold,root,steps,start,weights,eta,bright):
    dest=root/f'fold{fold}'
    dest.mkdir(exist_ok=True,parents=True)
    m=json.loads(z.read(f'fold{fold}/meta.json'))
    assert len(m['fit'])==97 and len(m['withhold'])==32
    assert not any(n.startswith('imG-03-') for n in m['fit']+m['withhold'])
    kx,ky=map(torch.from_numpy,load(z,fold,'kxy.npy'))
    # Observation batch is in training units, center followed by the 96 other training LEDs.
    target=torch.sqrt((torch.from_numpy(load(z,fold,'observed.npy')[:97])+.01).clamp_min(0))
    with np.load(BytesIO(z.read(f'fold{fold}/step{start:04d}/fit.npz'))) as state:
        obj=torch.from_numpy(state['object'].copy())
        pupil=torch.from_numpy(state['pupil'].copy())
        gain=torch.from_numpy(state['gains'].copy())[:,None,None]
        offset=torch.from_numpy(state['offsets'].copy())[:,None,None]
        old_loss=state['train_loss'].item()
    win=SpectralWindow(896,224,pupil.shape[0]//2)
    train=FPMForwardModel(win,kx[:97]/4,ky[:97]/4)
    test=FPMForwardModel(win,kx[97:]/4,ky[97:]/4)
    def fw(x,model):
        return model.capture_intensity(model.windowed_spectra(x[None],slice(None))*pupil)[0]
    def tv(x):
        z=torch.view_as_real(x)
        gx=z[:-1,1:]-z[:-1,:-1]
        gy=z[1:,:-1]-z[:-1,:-1]
        return (((gx.square()+gy.square()).sum(-1)+.008**2).sqrt()-.008).mean()
    def loss(x):
        prediction=torch.sqrt(fw(x,train)*gain+offset+.01)
        return (prediction-target).square().mean()
    ceiling=obj.abs().median()*1.05
    for weight in weights:
        name='plain' if weight==0 else 'tv_'+str(weight)
        if bright:name='bright_'+str(bright)+'_'+name
        if start==500 and bright==.035 and weight==.0015:name='early'
        record=[]
        point=obj.clone()
        current=point
        trace=1.
        tick=time.monotonic()
        for it in range(steps+1):
            # Log the objective at the extrapolated point before each update, then the final iterate.
            if it==steps:point=current
            point.requires_grad_(True)
            error=loss(point)
            variation=tv(point)
            excess=(point.abs()-ceiling).clamp_min(0).square().mean()
            value=error+weight*variation+bright*excess
            if it==0:assert abs(error.item()/old_loss-1)<1e-5
            assert torch.isfinite(value)
            record.append([fold,name,it,error.item(),variation.item(),excess.item(),value.item()])
            if it%12==0 or it==steps:
                print(fold,name,it,round(1000*error.item(),6),round(variation.item(),6),round(time.monotonic()-tick,1),flush=True)
            if it==steps:break
            grad=torch.autograd.grad(value*obj.numel(),point)[0]
            with torch.no_grad():
                update=point-eta*grad
                update=update/update.abs().clamp_min(1.)
                nxt=(1+np.sqrt(1+4*trace*trace))/2
                point=update+(trace-1)/nxt*(update-current)
                trace=nxt
                current=update
        with torch.no_grad():
            assert record[-1][-1]<record[0][-1]
            with (dest/(name+'.csv')).open('w',newline='') as f:
                w=csv.writer(f)
                w.writerow(['fold','condition','update','data_mse','variation','excess','total'])
                w.writerows(record)
            np.save(dest/(name+'.npy'),current.detach().numpy())
            np.save(dest/(name+'_pred.npy'),fw(current,test).numpy())
    for step in [200,500,1000]:
        with np.load(BytesIO(z.read(f'fold{fold}/step{step:04d}/fit.npz'))) as data:
            pupil=torch.from_numpy(data['pupil'])
            np.save(dest/(str(step)+'_pred.npy'),fw(torch.from_numpy(data['object']),test).numpy())

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('../imaged-stopping-models.zip'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--folds',type=int,nargs='+',default=range(4))
    p.add_argument('--weights',type=float,nargs='+',default=[.0015,0.])
    p.add_argument('--steps',type=int,default=48)
    p.add_argument('--eta',type=float,default=.45)
    p.add_argument('--start',type=int,default=1000)
    p.add_argument('--bright',type=float,default=0.)
    args=p.parse_args()
    with ZipFile(args.source) as z:
        for k in args.folds:run(z,k,args.output,args.steps,args.start,args.weights,args.eta,args.bright)
