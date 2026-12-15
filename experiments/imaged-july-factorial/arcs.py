import numpy as np
from scipy.fft import fft2,fftshift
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
