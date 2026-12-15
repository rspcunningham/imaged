"""Score saved model snapshots with a fixed common scale and disjoint masks."""
from pathlib import Path
import argparse, csv, json, time
import numpy as np

from score import mask_codes, calibrate, amplitude
HERE=Path(__file__).resolve().parent
TEMPLATE=json.loads((HERE/'mtf_template.json').read_text())
CODES=mask_codes()
VALID=CODES>=0
PHASES=[(CODES==j, (CODES!=j)&VALID) for j in range(4)]
assert all(s.sum()==7744 and q.sum()==23232 for s,q in PHASES)

def region(image,rect):
    y1,y2=(rect['y0']-248)*4,(rect['y1']-248)*4
    x1,x2=(rect['x0']-400)*4,(rect['x1']-400)*4
    assert 0<=y1<y2<=896 and 0<=x1<x2<=896
    return image[y1:y2,x1:x2]

def bar_response(image,roi):
    patch=region(image,roi['rect'])
    if roi['orientation']=='Y': patch=patch.T
    trim=int(round(.2*patch.shape[0]))
    profile=patch[trim:-trim].mean(axis=0)
    freq=2**(roi['group']+(roi['element']-1)/6)
    phase=np.arange(len(profile))*2*np.pi*1.12e-3/(2.7*4)*freq
    X=np.column_stack([np.ones_like(phase),np.cos(phase),np.sin(phase)])
    _,a,b=np.linalg.lstsq(X,profile,rcond=None)[0]
    return float(np.hypot(a,b))

def diagnostics(fit):
    im=np.abs(fit['object'].astype('complex128'))**2
    w=region(im,TEMPLATE['normalization_rois']['white'])
    x=dict(white_cv=w.std()/w.mean(),white_mean=w.mean(),
           pupil_na=fit['cutoff'].item()*4*2.7*.525/1.12,objective=fit['train_loss'].item())
    im/=w.mean()
    for g in [8,9]:
        vals=[]
        for roi in TEMPLATE['bar_rois']:
            if roi['group']==g:
                score=bar_response(im,roi)
                vals.append(score)
                x[f"g{g}e{roi['element']}{roi['orientation']}"]=score
        x[f'g{g}_median']=np.median(vals)
    return x

def view_score(p,y):
    target=amplitude(y)
    mse=[]; null=[]; params={}
    for j,(s,q) in enumerate(PHASES):
        g,b=calibrate(p[s],y[s],True)
        params[f'g{j}']=g
        params[f'b{j}']=b
        residual=amplitude(p[q]*g+b)-target[q]
        mse.append(float(np.mean(residual**2)))
        params[f'loss{j}']=mse[-1]
        const=max(target[s].mean(),.1)
        null.append(np.mean((const-target[q])**2))
    err=float(np.mean(mse))
    base=float(np.mean(null))
    return dict(mse=err,flat=base,relative=err/base,**params)

def write_csv(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)

def checkpoint(folder):
    start=time.monotonic()
    raw=np.load(folder/'raw.npy',mmap_mode='r')
    fit=np.load(folder/'fit.npz')
    y=np.load(folder.parent/'observed.npy',mmap_mode='r')
    meta=json.loads((folder.parent/'meta.json').read_text())
    step=int(folder.name[4:])
    names=meta['fit']+meta['withhold']
    assert raw.shape==y.shape==(129,224,224) and len(set(names))==129
    assert set(meta['halves']['A']).isdisjoint(meta['halves']['B'])
    assert len(meta['halves']['A'])==len(meta['halves']['B'])==16
    assert sorted(meta['withhold'])==sorted(meta['halves']['A']+meta['halves']['B'])
    base=dict(fold=meta['fold'],step=step)
    ratio=meta['train_scale']/meta['center_scale']
    out=[]; history=[]
    gains=fit['gains']; offsets=fit['offsets']
    for i,name in enumerate(names):
        p=raw[i].astype(float).clip(min=0.)
        obs=y[i].astype(float)
        if i<97:
            trained=p*float(gains[i])+float(offsets[i])
            history.append(np.mean((amplitude(trained)-amplitude(obs))**2))
        if i==0:
            assert name=='imG-00-00.npy'
            continue
        group='train' if i<97 else 'A' if name in meta['halves']['A'] else 'B'
        rec=dict(**base,filename=name,ring=int(name[4:6]),group=group,
                 **view_score(p,obs*ratio))
        out.append(rec)
    assert len(out)==128 and all(r['ring'] in (1,2,4,5,6) for r in out)
    diag=dict(**base,**diagnostics(fit))
    assert np.isclose(np.mean(history),diag['objective'],rtol=5e-6)
    for k in ['train','held','A','B']:
        sub=[r for r in out if (r['group']!='train' if k=='held' else r['group']==k)]
        diag[k]=np.mean([r['mse'] for r in sub])
        diag[k+'_relative']=np.mean([r['relative'] for r in sub])
    write_csv(folder/'views.csv',out)
    write_csv(folder/'diagnostics.csv',[diag])
    print(f"{meta['fold']} {step} {diag['objective']*1000:.6f} {diag['train']*1000:.6f} {diag['held']*1000:.6f} {time.monotonic()-start:.1f}",flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    parser.add_argument('--watch',action='store_true')
    a=parser.parse_args()
    while True:
        for p in sorted(a.results.glob('fold*/step*/ready')):
            if not (p.parent/'diagnostics.csv').exists():
                checkpoint(p.parent)
        if not a.watch or len(list(a.results.glob('fold*/step*/diagnostics.csv')))==212:break
        time.sleep(2)

if __name__=='__main__': main()
