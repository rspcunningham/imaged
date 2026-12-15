"""July chart registration and spectral analysis constants."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.fft import fft2,ifft2
R=Path(__file__).resolve().parent
I,T=R/'inputs',R/'tables'
I.mkdir(exist_ok=True);T.mkdir(exist_ok=True)
J=R.parent/'imaged-july-comparison'
N=896
W=np.s_[648:832,416:596]
steps=[200,500,1000]
edges=[(484,544,225),(605,669,593),(243,290,588)]
subjects=['square','8.1 Y','8.6 Y']
def prepare():
    import json
    if (I/'bright.npy').exists():return
    a=json.loads((J/'mtf_template.json').read_text())
    rows=[dict(name='square',axis='S',x=511.5,y=181,pitch=88/2.5)]
    for g in a['bar_rois']:
        group,element,axis,rect=[g[s] for s in ('group','element','orientation','rect')]
        if group<8:continue
        pitch=1000*4*2.7/(1.12*2**(group+(element-1)/6))
        rows.append(dict(name=f'{group}.{element} {axis}',axis=axis,pitch=pitch,
            x=(rect['x1']+rect['x0']-2*400)*2-.5,y=(rect['y1']+rect['y0']-2*248)*2-.5))
    pd.DataFrame(rows).to_csv(I/'nominal.csv',index=False)
    c=pd.read_csv(J/'tables'/'optics.csv').query('arm=="SN"')
    c.pivot(index=['fold','step'],columns='name',values='cycles_per_field').reset_index().to_csv(I/'support.csv',index=False)
    bf={}
    for k in range(4):
        path=J/'inputs'/f'fold{k}'
        data=np.load(path/'observed.npy')
        names=json.loads((path/'meta.json').read_text())['fit']
        assert len(names)==97 and all(not s.startswith('imG-03-') for s in names)
        for s,y in zip(names[:16],data[:16]):
            assert int(s.split('-')[1])<3
            bf[s]=y.astype(float)/y[162:208,104:149].mean()
        np.save(I/f'kxy{k}.npy',np.load(path/'kxy.npy')[:,:97])
        for n in steps:
            np.save(I/f'z{k}_{n}.npy',np.load(J/'results'/f'fold{k}'/'SN'/f'{n:04d}.npz')['object'])
    assert len(bf)==21
    np.save(I/'bright.npy',np.mean(list(bf.values()),axis=0))
def normalized(z):
    u=z[W]
    return z*np.exp(-1j*np.angle(u.mean())) / np.sqrt((abs(u)**2).mean())
def obj(k,step):
    return normalized(np.load(I/f'z{k}_{step}.npy').astype(complex))
def box(x,y,a,b,c,d,t=16):
    return np.sin(np.clip(np.minimum(x-a,b-x)/t,0,1)*np.pi/2)**2 * np.sin(np.clip(np.minimum(y-c,d-y)/t,0,1)*np.pi/2)**2
def masks(x,y):
    a=box(x,y,211,465,108,625,22)
    b=box(x,y,425,709,456,629,19)
    c=box(x,y,443,583,108,260,21)
    d=box(x,y,555,704,108,326,16)
    allmask=np.maximum.reduce([a,b,c,d])
    return {'full':allmask,'no86':np.maximum.reduce([a*box(x,y,0,896,0,525,15),b,c,d]),
            'no9':np.maximum.reduce([a,b,c]), 'no86or9':np.maximum.reduce([a*box(x,y,0,896,0,525,15),b,c]),
            'square':box(x,y,443,576,108,260,16),
            'only9':box(x,y,568,704,109,326,16),
            'coarse':np.maximum(b,c),'column':a,
            'noSquare':np.maximum.reduce([a,b,d*box(x,y,570,780,0,896,15)]),
            'no81':np.maximum.reduce([a*box(x,y,0,445,0,896,17),c,d]),
            'noEdges':np.maximum(a*box(x,y,0,445,0,525,16),d*box(x,y,570,780,0,896,15))}
def reference(params,scale=1.,duty=.5,dx=0,dy=0,angle=0.):
    out=np.zeros((N,N))
    co,si=np.cos(angle),np.sin(angle)
    for f in params.itertuples():
        cx,cy=f.x+dx,f.y+dy
        p=f.pitch*scale
        x0,x1=int(cx-1.7*p),int(cx+1.7*p)+1
        y0,y1=int(cy-1.7*p),int(cy+1.7*p)+1
        y,x=np.mgrid[y0:y1,x0:x1]
        u=(x-cx)*co+(y-cy)*si
        v=-(x-cx)*si+(y-cy)*co
        if f.axis=='Y':u,v=v,u
        def slab(z,width):return np.clip((width+1)/2-abs(z),0,1)
        h=slab(v,2.5*p)
        w=slab(u,2.5*p) if f.axis=='S' else sum(slab(u+j*p,p*duty) for j in [-1,0,1])
        out[y0:y1,x0:x1]-=h*w
    assert out.min()>=-1.00001
    return out
