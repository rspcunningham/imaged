"""Fit only center positions on the pooled low-resolution bright-field frames. Check alternate fits."""
from common import *
from scipy.optimize import least_squares
from scipy.special import ndtr
from scipy.ndimage import gaussian_filter
def estimate(data,start,sigma,free=False):
    r=np.arange(224)*4+1.5
    x,y=np.meshgrid(r,r)
    mask=masks(x,y)['full']
    valid=mask>0
    x,y,w,target=[q[valid] for q in (x,y,mask,data)]
    m=len(start)
    x0=np.r_[start.x,start.y,np.ones(m)*.9,1.,sigma,1.]
    tol=np.minimum(14,start.pitch*.25) if sigma<6 else 14
    bounds=[np.r_[start.x-tol,start.y-tol,np.ones(m)*.25,.8,sigma*.65,.91 if free else .99999999],
            np.r_[start.x+tol,start.y+tol,np.ones(m)*1.5,1.2,sigma*1.6,1.09 if free else 1.00000001]]
    points=[]
    for f in start.itertuples():
        ix=np.flatnonzero((abs(x-f.x)<f.pitch*1.4+48)&(abs(y-f.y)<f.pitch*1.4+48))
        points.append((f,ix,x[ix],y[ix]))
    def jacob(b):
        img=np.full_like(target,b[-3])
        J=np.zeros((len(x0),len(x)))
        J[-3]=1.
        sig=b[-2]
        def slab(d,lo,hi):
            a=(d-hi)/sig
            b=(d-lo)/sig
            g=np.exp(-a**2/2)/(2*np.pi)**.5/sig
            h=np.exp(-b**2/2)/(2*np.pi)**.5/sig
            return np.array((ndtr(b)-ndtr(a),g-h,a*g-b*h,hi*g-lo*h))
        for j,(f,ix,u,v) in enumerate(points):
            p=f.pitch*b[-1]
            def dim(d,bar):
                if bar:return sum(slab(d,p*(i-.25),p*(i+.25)) for i in (-1,0,1))
                return slab(d,-p*1.25,p*1.25)
            h,hx,hs,hp=dim(u-b[j],f.axis=='X')
            g,gy,gs,gp=dim(v-b[m+j],f.axis=='Y')
            t=-b[2*m+j]
            img[ix]+=t*h*g
            J[j,ix]=t*hx*g
            J[m+j,ix]=t*gy*h
            J[2*m+j,ix]=-h*g
            J[-2,ix]+=t*(hs*g+gs*h)
            J[-1,ix]+=t*(hp*g+gp*h)/b[-1]
        return (img-target)*w,(J*w).T
    fit=least_squares(lambda b:jacob(b)[0],x0,jac=lambda b:jacob(b)[1],bounds=bounds,ftol=1.e-7,loss='soft_l1',f_scale=.1)
    b=fit.x
    print('background, blur, relative pitch', b[-3:], 'rms', np.sqrt(np.mean(fit.fun**2)))
    out=start.copy()
    out.x=b[:m];out.y=b[m:2*m];out.pitch*=b[-1]
    return out
if __name__=='__main__':
    prepare()
    start=pd.read_csv(I/'nominal.csv')
    # Original ROIs for the vertical G9 bars include spaces to their right. Center starts on the triplets.
    start.loc[start.name.str.startswith('9') & (start.axis=='X'),'x']=[599.5,607.5,615.5]
    bf=np.load(I/'bright.npy')
    img=np.mean([abs(obj(k,500))**2 for k in range(4)],axis=0)
    pixel=gaussian_filter(img,3.).reshape(224,4,224,4).mean((1,3))
    df=start.copy()
    for label,d,s,f in [('bf',bf,8,False),('bfscale',bf,8,True),('recon',pixel,4,False),('reconscale',pixel,4,True)]:
        v=estimate(d,start if s>6 else pd.read_csv(T/"bf.csv"),s,f)
        v.to_csv(T/(label+'.csv'),index=False)
        for a in ['x','y']:df[label+a]=v[a]
    print(df.round(1).to_string(index=False))
