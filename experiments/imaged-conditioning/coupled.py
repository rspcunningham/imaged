"""Perturb whole annuli coherently. Keep full cross-terms between bands."""
from probe import *
from scipy import fft
from functools import lru_cache
F=2*G
U=512
CROP=np.arange(-U//2,U//2)%F
STACK=c.CDLL(str(R/'stack.so'))
STACK.bands.argtypes=[c.c_int,P,P,P,P,P,P,D,D,P,P]
STACK.bands.restype=None
K=92
r=np.fft.fftfreq(G)*G
rad=np.rint(np.hypot(r[:,None],r[None,:]))
BINS=[(0,25),(26,36),(37,42),(43,46),(47,50),(51,60),(61,82),(83,700)]
def kernel(x):
    beta=np.pi*np.sqrt(16*1.5**2-.8)
    v=1-(x/4)**2
    return np.where(v>0,np.i0(beta*np.sqrt(v.clip(min=0))),0.)
@lru_cache
def pre():
    # Same 8001-sample quadrature as the archived ImAGeD operator.
    nu=(np.arange(G)-G/2)/F
    tau=np.linspace(-4,4,8001)
    transfer=np.cos(2*np.pi*nu[:,None]*tau[None,:])@kernel(tau)*(tau[1]-tau[0])
    return (1/(G*transfer)).astype('f')
def spectrum(z):
    a=pre()
    crop=fft.fft2(np.roll(np.pad(z.astype('F')*a[:,None]*a[None,:],[(0,G),(0,G)]),(-G//2,-G//2),axis=(0,1)))
    return crop[np.ix_(CROP,CROP)]
def stencil(k):
    t=np.arange(-46,46)
    x=np.roll(t,46)-k
    ix=np.floor(2*x).astype(int)[:,None]+np.arange(-3,5)
    w=kernel(2*x[:,None]-ix)*np.exp(-1j*np.pi*x[:,None])
    assert ix.min()>=-U//2 and ix.max()<U//2
    return (ix+U//2).astype('i'),w.astype('F')
def columns(f,zother):
    z=f.z
    ft=fft.fft2(z)
    yield 'base',z
    for lo,hi in BINS:
        yield f'{lo}-{hi}',fft.ifft2(ft*((rad>=lo)&(rad<=hi)))
    # Remove a global complex rescaling from the earlier reconstruction.
    aux=zother*np.vdot(zother,z)/np.vdot(zother,zother)
    yield 'step',z-aux
    # Change only the exterior excess modulus in the three original halo strips.
    mask=np.zeros(z.shape,float)
    white=np.sqrt(np.mean(abs(z[648:832,416:596])**2))
    for x0,x1,y in [(484,544,225),(605,669,593),(243,290,588)]:
        mask[y:y+14,x0:x1]=1
    yield 'rim',z*np.maximum(0,1-white/np.maximum(abs(z),1e-7))*mask
    # Fine and coarse high-pass perturbations along the observed motion.
    delta=fft.fft2(z-aux)
    yield 'step_high',fft.ifft2(delta*(rad>=43))
    yield 'step_37to60',fft.ifft2(delta*((rad>=37)&(rad<=60)))
    # A local consistency check against direct tilted FFTs.
    X=np.arange(G)*2*np.pi*42/G
    yield 'check42',z*np.cos(X[None,:])
def run(k,step,arm='SN'):
    f=Fit(k,step,arm)
    t=time.monotonic()
    other=Fit(k,200 if step==1000 else 1000,arm)
    tags=[];stack=[];norm=[]
    for name,v in columns(f,other.z):
        tags.append(name);stack.append(spectrum(v))
        norm.append(np.sqrt(np.mean(abs(v.astype(complex))**2)))
    n=len(tags)
    stack=np.ascontiguousarray(stack,dtype='F')
    print(k,step,'prep',time.monotonic()-t,flush=True)
    J=np.empty((2*n,N*N),'f')
    s=np.empty((N,N),'f')
    checks=[];loss=[];raw=[]
    for j in range(97):
        x,a=stencil(f.kxy[0,j]);y,b=stencil(f.kxy[1,j])
        STACK.bands(n,ptr(stack),ptr(f.p),ptr(x),ptr(y),ptr(a),ptr(b),f.g[j],f.b[j],ptr(J),ptr(s))
        loss.append(f.loss(j,s))
        h=J.astype(float)
        raw.append(h@h.T/(N*N))
        if j in [0,10,19,42,95]:
            ref=f.setup(j)
            g,pr=gratings([[42,0]],True)
            value=pr[0,[0,2]]*.5/np.sqrt(ref*f.g[j]+f.b[j]+.01)
            err=np.linalg.norm(J[-4:-2]-value.reshape(2,-1))/max(1e-9,np.linalg.norm(value))
            check=np.linalg.norm(ref-s)/np.linalg.norm(ref)
            print(k,step,j,'err',err,check,'elapsed',time.monotonic()-t,flush=True)
            checks.append([err,check])
    H=np.array(raw)
    print(k,step,'train',np.mean(loss),f.train,'rel',abs(np.mean(loss)/f.train-1))
    assert abs(np.mean(loss)/f.train-1)<1e-5 and np.max(checks)<.001
    np.savez(R/'cache'/f'{arm}_{k}_{step}_bands.npz',fold=k,step=step,arm=arm,ring=f.ring,filename=f.name,
             fit_loss=f.train,loss=loss,tags=tags[1:],norm=norm,gram=H,checks=checks)
if __name__=='__main__':
    import sys
    for k in sys.argv[1:]:run(int(k[0]),int(k[1:]))
