"""All k coordinates and pupil radii are cycles per sensor pixel."""
from pathlib import Path
import sys,json
import numpy as np,torch
D=Path(__file__).resolve().parent
P=D.parent
W=P/'imaged-window'
PRE=D/'reference' if (D/'reference').exists() else P/'imaged-local-views'
sys.path[:0]=[str(W),str(P/'imaged-inverse-demo'),str(P/'imaged-july-factorial/vendor/src')]
from render import kx,ky,offset,rings,fw,pu,render
from imaged.core.forward import FPMForwardModel
from diversity import generate
C0=.15*1.12/(.525*2.7)
K0=torch.stack([kx[:97],ky[:97]],dim=-1).float()
R=np.array(rings)
def setup(seed,kind='train'):
    g=np.random.default_rng(seed)
    u=g.uniform
    k=K0.numpy().astype('d')
    if kind=='nominal':return K0.clone(),C0,np.zeros(3)
    scale=u(.89,1.12)
    # Illumination and objective scale vary partly independently.
    cutoff=u(.103,.136)
    rot=u(-np.pi,np.pi) if kind in ('train','rotate') else 0.
    jitter=u(.005,.055)
    for r in [1,2,4,5,6]:
        ii=R==r
        rad=np.linalg.norm(k[ii],axis=1)
        th=np.arctan2(k[ii,1],k[ii,0])+rot+u(-.05,.05)+g.normal(0,.035,ii.sum())
        rad=rad*scale*(1+u(-.035,.035)+u(-jitter,jitter,ii.sum()))
        k[ii]=np.stack([np.cos(th),np.sin(th)],1)*rad[:,None]
    aberr=g.uniform([-.32,-.16,-.16],[.32,.16,.16])
    return torch.tensor(k,dtype=torch.float32),cutoff,aberr
def mask(c,ab):
    v=fw.window.coords()
    y,x=torch.meshgrid(v,v,indexing='ij')
    rho=torch.hypot(x,y)
    r=c*144
    phase=ab[0]*(2*rho.square()/r**2-1)+ab[1]*((x*x-y*y)/r**2)+ab[2]*(2*x*y/r**2)
    return torch.polar(torch.sigmoid((r-rho)/.5),phase)
@torch.no_grad()
def simulate(a,p,k,c,ab,bg=offset):
    f=FPMForwardModel(fw.window,k[:,0]/4,k[:,1]/4)
    obj=torch.from_numpy(a)*torch.exp(1j*torch.from_numpy(p))
    out=f.capture_intensity(f.windowed_spectra(obj[None],slice(None))*mask(c,ab)[None,None])[0]
    return out+bg
def params(k,c,ab):
    return np.r_[c,ab,k.numpy().ravel()]
if __name__=='__main__':
    a,p=generate(99)
    ref=render(torch.from_numpy(a),torch.exp(1j*torch.from_numpy(p)))
    print(C0,(mask(C0,[0]*3)-pu[0]).abs().max(),(ref-simulate(a,p,*setup(1,'nominal'))).abs().max())
