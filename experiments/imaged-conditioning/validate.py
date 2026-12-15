"""Compare FFTW directional derivatives to the archived PyTorch model."""
from probe import *
import sys
sys.path.insert(0,str(S/'vendor'/'src'))
import torch
from imaged.core.forward import FPMForwardModel,SpectralWindow
@torch.no_grad()
def validate():
    torch.set_num_threads(1)
    f=Fit(0,1000)
    ids=[0,4,10,25,42,72,96]
    kx,ky=map(torch.from_numpy,f.kxy[:,ids]/G)
    fw=FPMForwardModel(SpectralWindow(G,N,46),kx,ky)
    p=torch.from_numpy(f.p)
    x,y=np.meshgrid(np.arange(G),np.arange(G))
    u=2*np.pi*(x*30+y*30)/G
    c,sin=np.cos(u),np.sin(u)
    z=f.z
    def prop(v):
        field=fw.windowed_spectra(torch.from_numpy(v.astype('complex64'))[None],slice(None))
        return fw.capture_intensity(field*p[None,None])[0].numpy().astype(float)
    a=np.stack([f.setup(j) for j in ids]).astype(float)
    ref=prop(z)
    perled=np.linalg.norm(a-ref,axis=(1,2))/np.linalg.norm(ref,axis=(1,2))
    out=[]
    for j in ids:
        f.setup(j)
        g,r=gratings([[30,30]],True)
        out.append(r[0])
    out=np.stack(out)
    errs=[]
    rate=.1 # Intensity is quadratic in the field, central difference exact
    for k,h in enumerate([c,sin,1j*c,1j*sin]):
        val=(prop(z*(1+rate*h))-prop(z*(1-rate*h)))*f.g[ids,None,None]/(2*rate)
        calc=out[:,k].astype(float)
        errs.append(np.linalg.norm(val-calc)/np.linalg.norm(val))
    f.setup(0)
    gram=gratings([[0,0]])[0,0]
    scale=gram[0,0]-gram[0,4]**2/gram[4,4]
    result=dict(led_indices=ids,raw_relative=perled.tolist(),grating_relative=errs,
                dc_phase_relative=gram[2,2]/gram[0,0],dc_scale_profile_relative=scale/gram[0,0])
    print(json.dumps(result,indent=2))
    assert max(errs)<1e-3 and max(perled)<1e-4 and abs(scale/gram[0,0])<1e-9 and gram[2,2]/gram[0,0]<1e-9
    (R/'tables'/'validation.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':validate()
