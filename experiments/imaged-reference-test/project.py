"""Measure DC order and residual field propagation in the archived July forward model."""
from pathlib import Path
import json,argparse,sys
import torch
import numpy as np
ROOT=Path(__file__).resolve().parent
J=ROOT.parent/'imaged-july-comparison'
sys.path.insert(0,str(J/'vendor'/'src'))
from imaged.core.forward import FPMForwardModel,SpectralWindow
def model(d):
    return FPMForwardModel(SpectralWindow(896,224,46),d[0]/4,d[1]/4)
def spec(fw,obj):
    return fw.windowed_spectra(obj[None],slice(None))
def read(fw,spec):
    return fw.capture_intensity(spec)[0].numpy()
@torch.no_grad()
def run(dest):
    dest.mkdir(exist_ok=True,parents=True)
    unit=torch.ones((896,896),dtype=torch.complex64)
    for k in range(4):
        path=J/'inputs'/f'fold{k}'
        m=json.loads((path/'meta.json').read_text())
        d=torch.from_numpy(np.load(path/'kxy.npy'))[:,97:].contiguous()
        names=m['withhold']
        assert d.shape==(2,32) and all(int(n[4:6])!=3 for n in names)
        rounded=torch.round(d*224)/224
        fw=model(d);ctrl=model(rounded)
        flat=spec(fw,unit)
        flat_int=spec(ctrl,unit)
        for step in (200,1000):
            check=np.load(J/'results'/f'fold{k}'/'SN'/f'{step:04}.npz')
            pupil=torch.from_numpy(check['pupil'])
            obj=torch.from_numpy(check['object'])
            c=obj.mean()
            whole=spec(fw,obj)*pupil
            dc=flat*pupil*c
            actual=read(fw,whole);ref=read(fw,dc);scat=read(fw,whole-dc)
            integer=read(ctrl,flat_int*pupil)
            local=read(fw,flat*pupil)
            cross=actual-ref-scat
            alt=read(fw,spec(fw,obj-c)*pupil)
            e=np.linalg.norm(alt-scat)/np.linalg.norm(alt)
            assert e<2e-5
            observed=path/'observed.npy'
            np.savez(dest/f'k{k}_{step}.npz',full=actual,dc=ref,rest=scat,rounded=integer,unit=local,
                shifts=(d*224).numpy(),cut=float(check['cutoff'].item())*896,
                c=c.numpy(),onaxis=abs(check['pupil'][0,0])**2,relerr=e)
            print('fold',k,step,'DC subtraction linearity relative error',e,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,default=ROOT/'cache')
    run(parser.parse_args().cache)
