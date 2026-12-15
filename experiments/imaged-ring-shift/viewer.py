"""Self-contained, offline comparison of the ten paired fits and high-frequency edits."""
import io,base64,json,csv
import numpy as np
from pathlib import Path
from PIL import Image
from target import build
from scipy.fft import fft2,ifft2
R=Path(__file__).resolve().parent
a,p,meta=build()
truth=a.astype(float)*np.exp(1j*p.astype(float))
u=np.fft.fftfreq(576)*896
mask=np.rint(np.hypot(u[:,None],u[None,:]))>=83
x0,y0,x1,y1=meta['white_rect']
def enc(z):
    intensity=abs(z)**2
    intensity/=intensity[y0:y1,x0:x1].mean()
    im=Image.fromarray(np.uint8(np.clip(np.rint(intensity*255/1.8),0,255)))
    fp=io.BytesIO();im.save(fp,format='PNG',compress_level=2)
    curves=[]
    for s in meta['squares']:
        if s['kind']!='plain':continue
        for dx,dy in [(1,0),(0,1),(-1,0),(0,-1)]:
            v=np.arange(-22,23)[None,:];d=(36+np.arange(-14,32))[:,None]
            curves.append(intensity[s['cy']+d*dy+dx*v,s['cx']+d*dx-dy*v].mean(1))
    return dict(img='data:image/png;base64,'+base64.b64encode(fp.getvalue()).decode(),
        curve=np.mean(curves,0).round(5).tolist(),rim=float(np.mean([t[14:28].max() for t in curves])-1))
def read(name):
    with (R/'tables'/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def run():
    edits={(e['tag'],e['gain'],int(e['step']),e['edit']):e for e in read('edits')}
    g=sorted(read('geometry'),key=lambda e:float(e['boundary']))
    main={'truth':enc(truth),'limits':[round(float(t['boundary']),1) for t in g]}
    for i,t in enumerate(g):
        tag=t['tag']
        for n in (200,1000):
            for arm in ['known','free']:
                z=np.load(R/'results'/(tag+'_'+arm)/f'{n:04d}.npz')['object'].astype(complex)
                Z=fft2(z);dt=fft2(truth/(np.vdot(z,truth)/np.vdot(z,z)))
                for key,zz in [('fitted',z),('zero83',ifft2(Z*~mask)),('restore83',ifft2(np.where(mask,dt,Z)))]:
                    e=edits[tag,arm,n,key]
                    out=enc(zz)
                    assert abs(out['rim']-float(e['rim']))<1e-6
                    for j in ['g9','rmse','train','held']:out[j]=float(e[j])
                    main[f'{i}-{n}-{arm}-{key}']=out
    (R/'viewer.html').write_text((R/'viewer.in.html').read_text().replace('__DATA__',json.dumps(main,separators=(',',':'),allow_nan=False)))
if __name__=='__main__':run()
