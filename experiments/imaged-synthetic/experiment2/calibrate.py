"""Check local scales and stable step sizes before comparing trajectories."""
from pathlib import Path
import sys,time
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent))
from run import setup,load_data,mse,HERE,torch,np,G
from target import build
data=load_data(HERE/'measurement.npz')
y=data['observed'][None,:97]
model,_=setup(data,'A')
ph=torch.exp(1j*model.object.phase.detach())
pu=model.pupil().detach()
g=model.illumination_gains().detach()[None,:,None,None]
b=model.backgrounds.incoherent_intensity().detach()[None,:,None,None]
fw=model.forward_model
def objective(amp):
    raw=fw.capture_intensity(pu[:,None]*fw.windowed_spectra(amp*ph,slice(None)))
    return mse(g*raw+b,y)
def init(start):
    if start=='native': z=model.object.raw_amplitude.detach().clone()
    else: z=torch.logit(torch.from_numpy(np.load(P/'smooth.npy'))[None])
    return z
if __name__=='__main__':
 for name in ['native','smooth']:
    z=init(name)
    for mode in ['direct','sigmoid']:
        def amp(x):return x.clamp(0,1) if mode=='direct' else x.sigmoid()
        v=(z.sigmoid() if mode=='direct' else z).requires_grad_()
        f=objective(amp(v))
        grad=torch.autograd.grad(f,v)[0]
        d=grad*G**2
        print(name,mode,'init',float(f.detach()),'grad*G²',d.abs().max().item(),d.square().mean().sqrt().item())
        with torch.no_grad():
            t=time.perf_counter()
            for j in [1,2,4,6,8,12,16,24]:
                lr=j*(16 if mode=='sigmoid' else 1)
                a1=amp(v-lr*d)
                print(lr,round(float(objective(a1)*1e6),2),round(float((a1-amp(v)).square().mean().sqrt()),5),flush=True)
            print('runtime',time.perf_counter()-t)
