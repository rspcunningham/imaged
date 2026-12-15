"""Measurements on July raw green sites. No fitted object or LED brightnesses."""
from pathlib import Path
import numpy as np,pandas as pd,json,sys
D=Path(__file__).resolve().parent
T=D/'tables'
A=D.parent/'imaged-july-comparison'
S=D.parent/'imaged-reference-test'
C=(512,360)
def read_green(src,filename):
    a=np.load(src/'captures'/filename)
    assert a.dtype==np.uint16 and a.shape==(1232,1232) and not (a%64).any()
    return np.stack([a[::2,1::2],a[1::2,::2]]).astype('f')/64
def selection(a,x,y):
    return a[...,y//2-56:y//2+56,x//2-56:x//2+56]
def extract(src):
    m=json.loads((src/'info.json').read_text())
    assert m['bayer_format']=='BGGR'
    entries=[d for d in m['captures'] if int(d['filename'].split('-')[1][:2])!=3]
    darks={}
    for d in entries:
        if not d['led_positions']:
            darks.setdefault(d['exposure'],[]).append(read_green(src,d['filename']))
    darks={e:np.mean(a,axis=0,dtype='d') for e,a in darks.items()}
    n=28 # 28 sensor-pixel squares, giving 44 x 44 sites
    rr=[]; boxes=[]; tiles=[]; figs={}
    regions={'crop':C,'upper_left':(112,112),'lower_right':(1120,1120),'center':(616,616),
             'upper_right':(1120,112),'lower_left':(112,1120),'mirror':(720,872)}
    has=(A/'inputs/fold0/meta.json').exists()
    if has:
        base=A/'inputs/fold0'
        manifest=json.loads((base/'meta.json').read_text())
        order=manifest['fit']+manifest['withhold']
        expected=np.load(base/'observed.npy',mmap_mode='r')
        wave=np.load(base/'kxy.npy').T*224
    for row in entries:
        if not row['led_positions']: continue
        fn=row['filename']; ring,led=map(int,fn[4:-4].split('-'))
        t=row['exposure'];g=read_green(src,fn);dark=darks[t]; z=g-dark
        xy=np.array([row['led_positions'][0][j] for j in 'xyz'])
        d=224*m['sensor_pixel_size']/m['magnification']/row['wavelength']*xy[:2]/np.linalg.norm(xy)
        assert len(row['led_positions'])==1
        v=z.mean(0)
        if ring in (0,4):figs[fn[4:-4]]=v.astype('f')
        y=selection(z,*C)
        o=dict(led=fn[4:-4],filename=fn,ring=ring,i=led,exposure_ms=1000*t,kx=d[0],ky=d[1],
            timestamp=row['captured_at'],full_mean=v.mean(),crop=y.mean(),full_max=g.max(),saturated=(g==1023).sum(),
            crop_saturated=(selection(g,*C)==1023).sum(),crop_raw=selection(g,*C).mean(),crop_dark=selection(dark,*C).mean(),
            g1=y[0].mean(),g2=y[1].mean(),crop_sd=y.std())
        if has:
            i=order.index(fn)
            assert np.max(abs(wave[i]-d))<1e-4
            comp=np.stack([expected[i,::2,1::2],expected[i,1::2,::2]])*manifest['train_scale']*t/64
            o.update(max_error=abs(comp-y).max(),demosaic_mean=expected[i].mean()*manifest['train_scale']*t/64)
            assert o['max_error']<.0005
        rr.append(o)
        for key,(cx,cy) in regions.items():
            a=selection(v,cx,cy)
            boxes.append(dict(led=o['led'],ring=ring,region=key,x=cx,y=cy,avg=a.mean(),sd=a.std(),median=np.median(a)))
        tiles.append(v.reshape(44,n//2,44,n//2).mean((1,3)))
    r=pd.DataFrame(rr)
    assert len(r)==129 and len(darks)==4
    r.to_csv(T/'captures.csv',index=False)
    pd.DataFrame(boxes).to_csv(T/'regions.csv',index=False)
    np.savez_compressed(T/'tiles.npz',raw=np.stack(tiles).astype('f'),led=r.led.to_numpy(dtype='U5'))
    print(r[r.led.isin(['04-03','04-15'])].T)
    print(r.groupby('ring').agg(['min','max'])[['saturated','crop_saturated','full_mean','crop']])
    if len(sys.argv)>2:np.savez(Path(sys.argv[2])/'fields.npz',**figs)
if __name__=='__main__':extract(Path(sys.argv[1]))
