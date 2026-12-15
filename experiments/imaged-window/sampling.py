"""Plot coordinates and fixed bar/edge scores inherited from the July studies."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates
D=Path(__file__).resolve().parent
P=D.parent
J=P/'imaged-july-whole'
S=P/'imaged-synthetic'
DEMO=P/'imaged-inverse-demo'
F=P/'imaged-july-factorial'
X0,Y0=396,76
rect=(452,94,692,419)
white=(504,410,549,426)
dx=1.12/2.7
def crop(a,box):
    x,y,r,b=box
    k=a.shape[0]//360
    assert a.shape==(360*k,360*k) and k in (1,4)
    return a[(y-Y0)*k:(b-Y0)*k,(x-X0)*k:(r-X0)*k]
EDGES=[(484,544,225),(605,669,593),(243,290,588)]
LABELS=['Square','8.1 Y','8.6 Y']
GRID=np.arange(-25,36)
STEPS=(200,500,1000)
LAYOUTS={n:pd.read_csv(F/'evaldata'/f'{n}.csv') for n in ['bf','recon']}
def profile(im,f,shift=0,scale=1):
    # Sample at subpixel locations along the normal to each triplet.
    u=np.arange(-125,126)/100
    v=np.linspace(-.6,.6,29)
    x,y=np.meshgrid(u*f.pitch*scale+shift,v*f.pitch*scale)
    if f.axis=='Y':x,y=y,x
    sample=map_coordinates(im,[y+f.y,x+f.x],order=1,mode='nearest')
    return u,sample.mean(0),sample
def bar_metrics(im,f,shift=0,scale=1):
    u,g,s=profile(im,f,shift,scale)
    # Mean over the inner half of each nominal dark stripe or bright gap.
    b0,g0,b1,g1,b2=[g[abs(u-x)<=.125].mean() for x in (-1,-.5,0,.5,1)]
    m0=g0-max(b0,b1)
    m1=g1-max(b1,b2)
    # Use exactly two cycles for quadrature and phase, without a fitted shift.
    valid=(u>=-1)&(u<1)
    phase=u[valid]*2*np.pi
    c,q=-2*np.mean(g[valid]*np.exp(1j*phase)).real,-2*np.mean(g[valid]*np.exp(1j*phase)).imag
    template=-np.cos(2*np.pi*u)
    corr=np.corrcoef(g,template)[0,1]
    pixels=s[:,valid]
    pixelcorr=np.corrcoef(pixels.ravel(),np.tile(template[valid],len(s)))[0,1]
    return dict(feature=f.name,group=int(f.name[0]),orientation=f.axis,
        pitch=f.pitch,cycles=896/f.pitch,bar0=b0,bar1=b1,bar2=b2,gap0=g0,gap1=g1,
        margin0=m0,margin1=m1,margin=min(m0,m1),ordered=int(min(m0,m1)>0),
        gaps=int(m0>0)+int(m1>0),gap_contrast=(m0+m1)/2,
        cosine=c,sine=q,magnitude=np.hypot(c,q),phase_error=abs(np.angle(c+1j*q,deg=True)),
        corr=corr,pixelcorr=pixelcorr)

