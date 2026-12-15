"""Edit only excess modulus immediately outside the three fixed edges."""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import argparse,json
import numpy as np

EDGES=[(484,544,225),(605,669,593),(243,290,588)]
WHITE=np.s_[648:832,416:596]
STEPS=[200,500,1000]
DOSES=[0.,.1,.25,.5,1.,-.1]

def array(z,f,fn):
    return np.load(BytesIO(z.read(f'fold{f}/'+fn)))

def edit(obj,dose):
    # Unit dose brings peaks to the white RMS amplitude. Do not raise darker pixels.
    w=np.sqrt(np.mean(abs(obj[WHITE])**2))
    mask=np.zeros(obj.shape,dtype=float)
    for x0,x1,y0 in EDGES:
        x=np.arange(x0-10,x1+10)
        y=np.arange(y0-4,y0+18)
        def ramp(lo,hi,idx,t):
            return np.cos(np.pi/2*np.maximum(0,np.maximum(lo-idx,idx-hi))/t)**2
        mask[np.ix_(y,x)]=ramp(y0,y0+13,y,4)[:,None]*ramp(x0,x1-1,x,10)
    amp=abs(obj)
    new_amp=np.minimum(1,amp-dose*mask*np.maximum(0,amp-w))
    new=obj*(new_amp/np.maximum(amp,1e-20))
    return new.astype(np.complex64)

def queries():
    # Three disjoint regions in sensor coordinates. The same indices apply to every fit.
    out=[]
    for x0,x1,y0 in EDGES:
        out.append(np.s_[y0//4-5:y0//4+10,x0//4-3:(x1+3)//4+3])
    return out

def project(z,f,dest):
    import torch
    from imaged.core.forward import FPMForwardModel,SpectralWindow
    dest.mkdir(exist_ok=True,parents=True)
    kx,ky=map(torch.from_numpy,array(z,f,'kxy.npy'))
    with torch.no_grad():
        for step in STEPS:
            with array(z,f,f'step{step:04}/fit.npz') as snap:
                obj=snap['object']
                pupil=torch.from_numpy(snap['pupil'])
                fw=FPMForwardModel(SpectralWindow(896,224,pupil.shape[0]//2),kx/4,ky/4)
                for dose in DOSES:
                    field=torch.from_numpy(edit(obj,dose))[None]
                    raw=fw.capture_intensity(pupil*fw.windowed_spectra(field,slice(None)))[0].numpy()
                    if dose==0:
                        ref=array(z,f,'observed.npy')[:97].astype(float)
                        base=raw[:97]*snap['gains'][:,None,None]+snap['offsets'][:,None,None]
                        err=np.mean((np.sqrt(base+.01)-np.sqrt((ref+.01).clip(min=0)))**2)
                        assert abs(err/float(snap['train_loss'])-1)<1e-5
                    np.save(dest/f'{step}_{dose}.npy',raw)
            print(f,step,'done',flush=True)
    (dest/'ready').touch()

def score(z,f,dest):
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'imaged-stopping'))
    from score import amplitude,calibrate
    from scipy.ndimage import maximum_filter
    meta=json.loads(z.read(f'fold{f}/meta.json'))
    names=meta['fit']+meta['withhold']
    ratio=meta['train_scale']/meta['center_scale']
    obs=array(z,f,'observed.npy').astype(float)
    boxes=queries()
    mask=np.zeros((224,224),int)
    for q in boxes:mask[q]+=1
    assert mask.max()==1
    support=~maximum_filter(mask.astype(bool),size=25,mode='constant',cval=True)
    support[::2,:]=False
    support[:,::2]=False
    assert not (support&mask.astype(bool)).any()
    data=[]
    for step in STEPS:
        with array(z,f,f'step{step:04}/fit.npz') as snap:
            g,b=snap['gains'].astype(float),snap['offsets'].astype(float)
        for dose in DOSES:
            raw=np.load(dest/f'{step}_{dose}.npy',mmap_mode='r')
            for i,n in enumerate(names):
                y=obs[i]
                p=raw[i].astype(float).clip(min=0)
                if i>=97:
                    gain,off=calibrate(p[support],y[support]*ratio,True)
                    scale=ratio
                else:
                    gain,off=g[i],b[i]
                    scale=1.
                row=dict(fold=f,step=step,removed=dose,filename=n,ring=int(n[4:6]),part='test' if i>=97 else 'fit',
                         gain=gain,background=off,calibration_count=support.sum() if i>=97 else 0)
                for j,q in enumerate(boxes):
                    err=amplitude(gain*p[q]+off)-amplitude(y[q]*scale)
                    row['edge'+str(j)]=np.mean(err**2)
                row['mean']=np.mean([row['edge'+str(j)] for j in range(3)])
                data.append(row)
    return data

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=Path('../imaged-stopping-models.zip'))
    p.add_argument('--cache',required=True,type=Path)
    p.add_argument('--score',action='store_true')
    p.add_argument('--wait',action='store_true')
    args=p.parse_args()
    with ZipFile(args.source) as z:
        if not args.score:
            for f in range(4):project(z,f,args.cache/f'probes{f}')
        else:
            import pandas as pd,time
            rows=[]
            for f in range(4):
                folder=args.cache/f'probes{f}'
                if args.wait:
                    while not (folder/'ready').exists():time.sleep(1)
                rows.extend(score(z,f,folder))
                print('Scored',f,flush=True)
            d=pd.DataFrame(rows)
            assert len(d)==4*129*len(STEPS)*len(DOSES)
            d.to_csv('tables/probe.csv',index=False)
            for part in ['fit','test']:
                s=d[d.part==part].groupby(['step','removed'])[['mean','edge0','edge1','edge2']].mean()
                pct=100*(s.div(s.xs(0.,level='removed'),level='step')-1)
                pct.to_csv('tables/probe_'+part+'.csv')
                print(part,pct.round(3).to_string(),flush=True)
