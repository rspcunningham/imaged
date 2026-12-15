"""Evaluate a single saved one-pass model. All shifts are reversed before scoring."""
from settings import *
import json,sys,hashlib,csv,torch,numpy as np
from direct import Transformer
sys.path.insert(0,str(DEMO))
from reconstruct import Inverse
from score_chart import score

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def write(dest,rows):
    with dest.open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)

@torch.inference_mode()
def evaluate(key,at=None):
    suffix=key if at is None else f'{key}_{at}'
    dest=D/suffix
    dest.mkdir(exist_ok=True)
    path=file(key,at)
    digest=sha(path)
    if key in ('base','cnn'):
        meta=json.loads((ORIG/'frozen.json').read_text())
        assert digest==meta['sha256']['cnn' if key=='cnn' else 'transformer']
    model=Inverse() if key=='cnn' else Transformer()
    net=torch.load(path,map_location='cpu',weights_only=True)
    model.load_state_dict(net)
    model.eval().requires_grad_(False)
    predict=model if key=='cnn' else model.predict
    full=at is None
    for case in ['syn','july']:
        src=DEMO/'views.npy' if case=='syn' else J/'observations.npy'
        y=torch.from_numpy(np.load(src)).clamp_min(0)[None]
        n=y.shape[-1];assert y.shape==(1,97,n,n) and n in (144,360)
        rows=[];crops=[];controls={}
        # For the July shift tests we can restrict the forward pass to a grid-aligned region with a generous margin.
        # Its origin is a multiple of 8, so both 4-token attention windows have the same alignment as in the full pass.
        if case=='july':
            y0,x0=184,24
            region=(slice(860,1340),slice(220,732))
            ysmall=y[:,:,y0:360,x0:216].contiguous()
            loc=(slice(860-4*y0,1340-4*y0),slice(220-4*x0,732-4*x0))
        else:
            region=(slice(64,-64),slice(64,-64))
            loc=region
            ysmall=y
        base=predict(y)[0].numpy()
        assert np.all(np.isfinite(base)) and base.shape==(4*n,4*n)
        if key in ['base','cnn'] and full:
            old=ORIG/f"{case}_{'cnn' if key=='cnn' else 'transformer'}.npy"
            assert np.max(np.abs(base-np.load(old)))<2.e-5
        if full:np.save(dest/f'{case}.npy',base)
        for dy,dx in [(i,j) for i in range(8) for j in range(8)]+[(0,8),(8,0)]:
            out=predict(torch.roll(ysmall,(dy,dx),(2,3)))[0]
            shifted=torch.roll(out,(-4*dy,-4*dx),(0,1)).numpy()
            use=shifted[loc]
            if (dy,dx)==(0,0):
                assert np.max(abs(use-base[region]))<2.e-5
            if full and case=='july' and (dy,dx) in [(1,0),(7,7),(0,8)]:
                raw=predict(torch.roll(y,(dy,dx),(2,3)))[0]
                undo=torch.roll(raw,(-4*dy,-4*dx),(0,1)).numpy()
                assert np.max(abs(use-undo[region]))<2.e-5
            if case=='syn':
                data=score(shifted)
                # True scene positions, arrays saved at full precision.
                bars=np.stack([shifted[cy-32:cy+32,460:524] for cy in (341,470)])
            else:
                # Keep all scoring strips and the full 9.3 pair.
                data={}
                bars=use[932-860:1004-860,600-220:720-220].copy()
                strips=[]
                for l,r,h in [(500,560,913),(621,685,1281),(259,306,1276)]:
                    strips.append((use[h-860:h-860+14,l-220:r-220].astype(float)**2).mean(1).max())
                data=dict(zip(['square','g81','g86'],strips))
            rows.append(dict(model=key,dy=dy,dx=dx,interior_change=float(np.mean((use-base[region])**2)**.5),**data))
            crops.append(bars)
        np.save(dest/(case+'_crops.npy'),np.stack(crops))
        write(dest/(case+'_raw.csv'),rows)
        print(suffix,case,rows[0],rows[-2]['interior_change'],flush=True)
        if case=='july':
            white=base[1336:1400,432:612].astype(float)**2
            (dest/'white.txt').write_text(repr(float(white.mean())))
    assert sha(path)==digest and all(torch.equal(v,net[name]) for name,v in model.state_dict().items())
    (dest/'frozen.json').write_text(json.dumps(dict(model=key,checkpoint=path.name,sha256=digest),indent=2))
if __name__=='__main__':
    torch.set_num_threads(1)
    for k in sys.argv[1:]:evaluate(k)
