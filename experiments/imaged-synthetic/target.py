"""A fixed synthetic phase and amplitude chart at the July microscope pitch."""
import numpy as np
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
N,R=144,4
G=N*R
DX=1.12/(2.7*R)
WHITE=.55
BLACK=.000001
PITCH_MM=DX/1000
WHITE_PATCH=(80,534,495,556)
FREQ=[(8,1),(8,5),(9,1),(9,2),(9,3)]
def build():
    yy,xx=np.mgrid[:G,:G]
    a=np.full((G,G),WHITE)
    p=np.zeros_like(a)
    meta=dict(sensor=N,ratio=R,pixel_um=DX,clear_amplitude=WHITE,dark_amplitude=BLACK,
              white_rect=WHITE_PATCH,squares=[],bars=[])
    for j,(cx,cy,kind,angle) in enumerate([
            (72,74,'plain',0),(211,74,'planted',0),(354,77,'plain',0),(493,77,'planted',0),
            (75,208,'plain',0),(211,208,'slant',12),(354,208,'phase',0),(493,208,'mixed',0)]):
        t=np.deg2rad(angle)
        x=(xx-cx)*np.cos(t)+(yy-cy)*np.sin(t)
        y=(yy-cy)*np.cos(t)-(xx-cx)*np.sin(t)
        d=np.maximum(abs(x),abs(y))-35.5
        if kind in ('plain','planted','slant'):a[d<0]=BLACK
        if kind=='phase':p[d<0]=.75
        if kind=='mixed':p[d<0]=-.60;a[d<0]=.45*WHITE
        if kind=='planted':
            mask=(d>=0)&(d<23)
            a[mask]=WHITE*np.sqrt(1+.18*np.exp(-.5*((d[mask]-7.5)/3.5)**2))
        meta['squares'].append(dict(id=j,cx=cx,cy=cy,kind=kind,angle=angle,half=35.5))
    for axis,cy in [('X',341),('Y',470)]:
        for cx,(group,element) in zip([76,201,300,396,492],FREQ):
            freq=2**(group+(element-1)/6)
            pitch=1/(PITCH_MM*freq)
            u,v=(xx-cx,yy-cy) if axis=='X' else (yy-cy,xx-cx)
            for j in [-1,0,1]:
                a[(abs(u-j*pitch)<pitch/4)&(abs(v)<1.25*pitch)]=BLACK
            meta['bars'].append(dict(group=group,element=element,axis=axis,frequency_lpmm=freq,pitch=pitch,cx=cx,cy=cy))
    assert a.max()<1 and a.min()>0
    a,p=a.astype(np.float32),p.astype(np.float32)
    return a,p,meta
if __name__=='__main__':
    a,p,meta=build()
    (HERE/'chart.json').write_text(json.dumps(meta,indent=2)+'\n')
    np.savez_compressed(HERE/'truth.npz',amplitude=a,phase=p)
