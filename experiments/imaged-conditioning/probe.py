"""Evaluate local grating tangents on the original 97 training LEDs."""
import ctypes as c,json,time,argparse
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
S=R.parent/'imaged-july-comparison'
LIB=c.CDLL(str(R/'tangent.so'))
P=c.c_void_p;D=c.c_double
LIB.prepare.argtypes=[P,P,D,D,D,D,P]
LIB.gratings.argtypes=[c.c_int,P,P,P]
LIB.custom.argtypes=[P,P,P]
for f in [LIB.prepare,LIB.gratings,LIB.custom]:f.restype=None
def ptr(a):return None if a is None else a.ctypes.data
G=896;N=224
class Fit:
 def __init__(self,k,step,arm='SN'):
    folder=S/'inputs'/f'fold{k}'
    m=json.loads((folder/'meta.json').read_text())
    self.name=np.asarray(m['fit'])
    self.ring=np.array([int(s[4:6]) for s in self.name])
    assert np.array_equal(np.bincount(self.ring),[1,6,9,0,18,27,36])
    self.y=np.load(folder/'observed.npy',mmap_mode='r')[:97]
    self.kxy=np.load(folder/'kxy.npy')[:,:97].astype(float)*224.
    with np.load(S/'results'/f'fold{k}'/arm/f'{step:04}.npz') as f:
        self.z,self.p,self.g,self.b=[np.ascontiguousarray(f[q]) for q in ['object','pupil','gains','offsets']]
        self.train=float(f['train_loss'])
        self.radius=float(f['cutoff'].item())*896
    assert np.all((np.linalg.norm(self.kxy,axis=0)<self.radius)==(self.ring<3))
    assert self.z.dtype==self.p.dtype==np.complex64 and self.z.shape==(896,896) and self.p.shape==(92,92)
    assert min(self.g.min(),self.b.min())>0
 def setup(self,j):
    s=np.empty((N,N),np.float32)
    LIB.prepare(ptr(self.z),ptr(self.p),*self.kxy[:,j],float(self.g[j]),float(self.b[j]),ptr(s))
    return s
 def loss(self,j,s):
    return np.mean((np.sqrt(s.astype(float)*self.g[j]+self.b[j]+.01)-np.sqrt((self.y[j].astype(float)+.01).clip(min=0)))**2)
def gratings(xy,preview=False):
    xy=np.ascontiguousarray(xy,dtype=np.int32)
    gram=np.empty((len(xy),2,6,6))
    p=np.empty((len(xy),4,N,N),np.float32) if preview else None
    LIB.gratings(len(xy),ptr(xy),ptr(gram),ptr(p))
    return (gram,p) if preview else gram
def custom(dz,preview=False):
    dz=np.ascontiguousarray(dz,dtype=np.complex64)
    gram=np.empty((2,6,6))
    p=np.empty((4,N,N),np.float32) if preview else None
    LIB.custom(ptr(dz),ptr(gram),ptr(p))
    return (gram,p) if preview else gram
def grid():
    radii=[4,8,12,16,20,24,26,28,30,32,34,36,38,40,41,42,43,44,46,48,50,52,56,60,65,70,75,80,85,90,100]
    theta=np.arange(8)*np.pi/8
    xy=np.rint(np.array(radii)[:,None,None]*np.stack([np.cos(theta),np.sin(theta)],axis=1)).reshape(-1,2).astype(int)
    return xy,np.repeat(radii,8),np.tile(theta*180/np.pi,len(radii))
def run(k,step,arm,n='grid'):
    fit=Fit(k,step,arm)
    xy,r,a=grid()
    if n=='lite':
        sel=np.isin(r,[8,24,32,38,40,42,44,46,50,56,65,80])&(a%45==0)
        xy,r,a=xy[sel],r[sel],a[sel]
    elif n=='pilot':
        xy,r,a=xy[:60],r[:60],a[:60]
    l=[];rows=[];t=time.monotonic()
    for j in range(97):
        s=fit.setup(j)
        l.append(fit.loss(j,s))
        rows.append(gratings(xy))
        if j in [0,4,15,48,96]: print(k,step,arm,n,j,'seconds',time.monotonic()-t,flush=True)
        if n=='pilot' and j==4:return
    print('Loss',np.mean(l),'expected',fit.train,'relative',abs(np.mean(l)/fit.train-1))
    assert abs(np.mean(l)/fit.train-1)<1e-5
    np.savez(R/'cache'/f'{arm}_{k}_{step}_{n}.npz',loss=l,fit_loss=fit.train,ring=fit.ring,filename=fit.name,xy=xy,r=r,a=a,gram=np.asarray(rows),radius=fit.radius)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('fold',type=int)
    p.add_argument('step',type=int)
    p.add_argument('--arm',default='SN')
    p.add_argument('--mode',default='grid')
    args=p.parse_args()
    run(args.fold,args.step,args.arm,args.mode)
