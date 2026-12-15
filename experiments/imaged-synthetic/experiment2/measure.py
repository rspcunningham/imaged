"""All diagnostic masks are fixed from the chart. No mask enters the fit."""
import numpy as np
from pathlib import Path
import sys
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent))
from target import build,WHITE,WHITE_PATCH,BLACK,G
a0,ph0,meta=build()
u=np.arange(-14,32)
coords=[];planted=[]
y,x=np.indices((G,G))
plain=np.zeros((G,G),bool)
for box in meta['squares']:
    if box['kind'] not in ('plain','planted'):continue
    cy,cx=box['cy'],box['cx']
    if box['kind']=='plain':
        plain|=(np.maximum(abs(y-cy),abs(x-cx))<=35)
    for c,s in [(1,0),(0,1),(-1,0),(0,-1)]:
        v=np.arange(-22,23)[None,:]
        d=u[:,None]+36
        (coords if box['kind']=='plain' else planted).append((cy+s*d+c*v,cx+c*d-s*v))
Y,X=np.moveaxis(np.array(coords),1,0)
PY,PX=np.moveaxis(np.array(planted),1,0)
assert Y.shape==(12,46,45)
assert np.all(a0[Y[:,u<0],X[:,u<0]]==BLACK) and np.all(a0[Y[:,u>=0],X[:,u>=0]]==WHITE)
dark=a0==BLACK
x0,y0,x1,y1=WHITE_PATCH
def metrics(a):
    h=a[Y,X].astype(float)
    white=(a[y0:y1,x0:x1].astype(float)**2).mean()
    p=(h*h).mean(2)
    v=p[:,14:28]
    inner=h[:,12:14]
    opaque=a[plain].astype(float)
    plant=(a[PY[:,14:28],PX[:,14:28]].astype(float)**2).mean(2).max(1).mean()/white-1
    hp=v.max(1).mean()
    return dict(halo=hp/white-1,halo_abs=hp/WHITE**2-1,mean_curve_peak=v.mean(0).max()/WHITE**2-1,
                trough=1-p[:,26:39].min(1).mean()/white,white=white,
                first=p[:,14].mean()/WHITE**2,second=p[:,15].mean()/WHITE**2,
                dark_adjacent=(inner**2).mean()/WHITE**2,dark_rms=np.sqrt((opaque**2).mean())/WHITE,
                dark_zero=(opaque==0).mean(),dark_amplitude=opaque.mean()/WHITE,
                clear_2=p[:,14:16].mean()/WHITE**2,peak_row=v.argmax(1).mean(),planted=plant)
