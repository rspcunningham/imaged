"""In-crop bright-field initialization. No physical units or chart geometry."""
import numpy as np, json,sys
from pathlib import Path
from scipy.fft import fft2,fftshift
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import minimize
D=Path(__file__).resolve().parent
def data(k):
    base=D/'inputs'/f'fold{k}'
    names=json.loads((base/'names.json').read_text())
    ring=np.array([int(n[4:6]) for n in names])
    assert not (ring==3).any()
    ang=np.array([int(n[7:9])*2*np.pi/(ring==r).sum() for n,r in zip(names,ring)])
    return np.load(base/'observed.npy',mmap_mode='r'),ring,ang
def estimator(y,r,t,center=(112,112),size=224):
    top,left=center[1]-size//2,center[0]-size//2
    use=(r>0)&(r<3)
    r,t=r[use],t[use]
    w=np.hanning(size);w=w[:,None]*w[None,:]
    a=y[use,top:top+size,left:left+size]
    a=(a-(a*w).sum((1,2),keepdims=True)/w.sum())*w
    b=abs(fftshift(fft2(a,s=(448,448)),axes=(-2,-1)))
    z=np.log(np.maximum(b[:,44:405,44:405],1.e-10))
    for j in (1,2):
        mask=r==j
        z[mask]-=z[mask].mean(0)
    z=gaussian_filter(z,(0,.95,.95))
    # Two arcs paired with the known clockwise sequence up to a common rotation.
    theta=-np.pi/2-t
    phi=np.linspace(-np.pi*.48,np.pi*.48,56)
    sep=1.65*224/size
    def score(param):
        R,K1,K2,rot,dx,dy=param
        th=theta+rot
        c=np.where(r==1,K1,K2)
        ang=th[:,None]+phi
        x=180+2*(dx+c*np.cos(th))[:,None]; y=180+2*(dy+c*np.sin(th))[:,None]
        co=np.cos(ang);si=np.sin(ang)
        def sample(rad):
            u=x+2*rad*co;v=y+2*rad*si
            i=np.broadcast_to(np.arange(len(t))[:,None],u.shape)
            return map_coordinates(z,(i,v,u),order=1,mode='nearest').mean()
        return sample(R-sep)-sample(R+sep)
    return score
def estimate(k):
    imgs,ring,ang=data(k)
    y,r,t=imgs[:97],ring[:97],ang[:97]
    score=estimator(y,r,t)
    grid=[]
    for rad in range(8,45,2):
        for dx in np.arange(-.4,.401,.1)*rad:
            for dy in np.arange(-.4,.401,.1)*rad:
                v=[rad,rad/3,rad*2/3,0,dx,dy]
                grid.append((score(v),v))
    _,start=max(grid)
    R=start[0]
    def obj(x):return -score([*x[:3],x[3]/R,*x[4:]])
    fit=minimize(obj,start,method='Powell',bounds=[(R-3,R+3),(R/3-3,R/3+3),(R*2/3-3,R*2/3+3),(-3,3),(start[4]-4,start[4]+4),(start[5]-4,start[5]+4)])
    v=fit.x;v[3]/=R
    # Slope of the field displacement across four overlapping subwindows.
    xx=[];rr=[]
    for x in [72,152]:
        for yc in [72,152]:
            w=estimator(y,r,t,(x,yc),144)
            sh=minimize(lambda a:-w(np.r_[v[:4],a]),v[4:],bounds=[(c-3,c+3) for c in v[4:]],method='Powell').x
            xx.extend([(x-112)/224,(yc-112)/224]);rr.extend(sh-v[4:])
    curvature=np.dot(xx,rr)/np.dot(xx,xx)
    out=dict(fold=k,coarse=start,pupil=v[0],inner=v[1:3].tolist(),rotation=v[3],dx=v[4],dy=v[5],curve=curvature,quadrant_deltas=np.round(rr,4).tolist(),score=score(v))
    print(out,flush=True)
    (D/'inputs'/f'fold{k}'/'seed.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    for k in range(4):estimate(k)
