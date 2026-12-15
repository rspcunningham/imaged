"""Bright-field pupil-arc check. Same semicircular score as the original angular survey."""
from extract import *
from scipy.fft import fftshift,fft2
from scipy.ndimage import gaussian_filter,map_coordinates
def scan(a,d):
    w=np.hanning(224)
    win=w[:,None]*w[None,:]
    c=(a*win).sum(axis=(1,2),keepdims=True)/win.sum()
    ft=fftshift(fft2((a-c)*win,s=(448,448)),axes=(-2,-1))
    z=np.log(np.maximum(abs(ft[:,114:335,114:335]),1e-9))
    z=gaussian_filter(z-z.mean(axis=0),(0,.9,.9))
    u=np.arange(-12,13,dtype=float)
    dy,dx=np.meshgrid(u,u,indexing='ij')
    ph=np.linspace(-np.pi*.48,np.pi*.48,65)
    curves=[]
    for j,t in enumerate(np.arctan2(d[1],d[0])):
        def delta(r):
            px=(d[0,j]+dx.ravel()[:,None]+r*np.cos(ph+t))*2+110
            py=(d[1,j]+dy.ravel()[:,None]+r*np.sin(ph+t))*2+110
            return map_coordinates(z[j],[py,px],order=1).mean(-1)
        curves.append((delta(25.5-1.65)-delta(25.5+1.65)).reshape(len(u),len(u)))
    v=np.mean(curves,axis=0)
    y,x=np.unravel_index(np.argmax(v),v.shape)
    return dict(dx=u[x],dy=u[y],peak=v[y,x],at_zero=v[12,12])
def check(path):
    z=np.load(path/'arcs.npz')
    b=[]
    for name in z.files:
        if name=='d':continue
        for j,sel in [(1,slice(8)),(2,slice(8,20))]:
            b.append(dict(ring=j,model=name,**scan(z[name][sel],z['d'][:,sel])))
    a=pd.DataFrame(b)
    print(a.round(3))
    a.to_csv(T/'crop_arcs.csv',index=False)
if __name__=='__main__':check(Path(sys.argv[1]))
