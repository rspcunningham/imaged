"""Frozen inverse, synthetic paired texture intervention. No training."""
from pathlib import Path
import sys,csv,numpy as np,torch,hashlib
D=Path(__file__).resolve().parent
P=D.parent
sys.path[:0]=[str(P/k) for k in ['imaged-inverse-demo','imaged-inverse-large','imaged-inverse','imaged-july-factorial/vendor/src','imaged-synthetic','imaged-synthetic/experiment2']]
from reconstruct import load_model
from diversity import generate,FAMILIES
from model import render,G
from run import RINGS
assert np.all(RINGS[:16]<3) and np.all(RINGS[16:97]>3)
assert hashlib.sha256((P/'imaged-inverse-demo/large_long_10000.pt').read_bytes()).hexdigest()=='02c6c6b4af0d0904d9bdebc303b01b19e1d21d420456f2d1b02d4996d33db460'
net=load_model().requires_grad_(False)
torch.set_num_threads(2)
k=np.fft.fftfreq(G)*G
radius=np.hypot(k[:,None],k[None,:])
band=(radius>=37)&(radius<41)
# The 9.3 pitch gives 38.53 cycles across the field. The largest inner pupil reaches 27.94 cycles.
def perturb(seed):
    z=np.random.default_rng(seed).standard_normal((G,G))
    q=np.fft.ifft2(np.fft.fft2(z)*band).real
    taper=np.sin(np.pi*np.arange(G)/G)**4
    q*=taper[:,None]*taper[None,:]
    return (.12*q/abs(q).max()).astype('f')
@torch.no_grad()
def run():
    data=[]
    phase=torch.ones((G,G),dtype=torch.complex64)
    for j in range(32):
        i=40000+(j//4)*8+[0,2,5,6][j%4]
        amp,_=generate(i)
        base=.15+.7*amp
        d=perturb(7158+j)
        target=torch.from_numpy(np.stack([base+d,base-d]))
        assert target.min()>0 and target.max()<1
        y=torch.stack([render(a,phase) for a in target])
        delta=y[0]-y[1]
        if j==0:print([(k, float(delta[k].square().mean().sqrt()),float(delta[k,36:108,36:108].square().mean().sqrt())) for k in (0,1,5,9,12,15,16,40,76,82)])
        both=net(y).numpy()
        # Match the inner measurements bit for bit. Outer exposures retain the physical signal.
        y[:,:16]=y[:,:16].mean(0,keepdim=True).clone().expand(2,-1,-1,-1)
        assert torch.equal(y[0,:16],y[1,:16])
        a=net(y).numpy()
        change=(a[0].astype('d')-a[1])/2
        diff=change[144:-144,144:-144].ravel()
        truth=d[144:-144,144:-144].astype(float).ravel()
        control=perturb(7158+((j+1)%32))[144:-144,144:-144].astype(float).ravel()
        def corr(a,b):
            return np.corrcoef(a,b)[0,1]
        data.append(dict(scene=i,family=FAMILIES[i%8],inner_mismatch=float(delta[:16].square().mean().sqrt()),outer_rms=float(delta[16:].square().mean().sqrt()),signed_response=diff@truth/(truth@truth),corr=corr(diff,truth),unmodified_corr=corr((both[0]-both[1])[144:-144,144:-144].ravel(),truth),wrong_corr=corr(diff,control),relative_change_rmse=np.linalg.norm(diff-truth)/np.linalg.norm(truth),sign_acc=np.mean((diff*truth)>0)))
        if j==0:np.savez(D/'probe_example.npz',base=base,perturbation=d,change=change,inner=y[0,0].numpy(),a=a)
    with open(D/'paired_probe.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
    for key in list(data[0])[2:]:
        a=np.array([r[key] for r in data])
        print(key,'mean min max #positive',a.mean(),a.min(),a.max(),(a>0).sum())
if __name__=='__main__':run()
