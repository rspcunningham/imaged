"""8192-scene runs, exactly the same sampler, with an in-memory cache of the pixels needed in 10k steps."""
import csv,sys,hashlib,time,os,multiprocessing as mp,mmap
from pathlib import Path
import numpy as np
import torch
from render import render,offset
from diversity import generate,FAMILIES,G
from sampler import size_info
from fit import schedule,Train,D,BASE

bg=(offset+.01).sqrt()
def allocate(shape,dtype):
    nbytes=int(np.prod(shape))*np.dtype(dtype).itemsize
    return np.ndarray(shape,dtype=dtype,buffer=mmap.mmap(-1,nbytes))
@torch.no_grad()
def sim(i):
    a,p=generate(i)
    sha=hashlib.sha256(a.tobytes()+p.tobytes()).hexdigest()
    if i<2048:assert sha==old[i]
    xx=torch.from_numpy(a)
    ph=torch.exp(1j*torch.from_numpy(p))
    sig=((render(xx,ph)+.01).sqrt()-bg).half()
    assert torch.isfinite(sig).all()
    if block==0:
        f=sig.float()
        av[i]=f.sum((1,2)).numpy()
        sq[i]=f.square_().sum((1,2)).numpy()
    ids=order[ptr[i]:ptr[i+1]]
    pixels=np.zeros((144,144),np.int32)
    for k in ids:
        _,y,x=z[k].tolist()
        pixels[y:y+28,x:x+28]=1
        targets[k]=a[4*y+24:4*y+88,4*x+24:4*x+88]
    take=np.flatnonzero(pixels)
    assert take.size==idx[i+1]-idx[i]
    if len(ids):
        # Residual signals use the original half precision. Only lose duplicate copies of the same pixel.
        bank[idx[i]:idx[i+1]]=sig.numpy().reshape(97,-1)[:,take].T
        pixels.ravel()[take]=np.arange(idx[i],idx[i+1],dtype=np.int32)
        for k in ids:
            _,y,x=z[k].tolist()
            lut[k]=pixels[y:y+28,x:x+28]
        if i%251==0 or testing:
            for k in ids:
                _,y,x=z[k].tolist()
                assert np.array_equal(bank[lut[k]].transpose(2,0,1),sig[:,y:y+28,x:x+28].numpy())
                assert np.array_equal(targets[k],xx[4*y+24:4*y+88,4*x+24:4*x+88].half().numpy())
    return i,FAMILIES[i%8],sha

def state_step(steps):
    p=D/f'm8192_{steps}_state.pt'
    return torch.load(p,map_location='cpu',weights_only=True)['step'] if p.exists() else 0

def cache_batch(t,bs=10):
    st=t*bs
    ids=torch.from_numpy(lut[st:st+bs].reshape(-1))
    v=torch.index_select(data,0,ids).view(bs,28,28,97).permute(0,3,1,2)
    return v.float()+bg,torch.from_numpy(targets[st:st+bs]).float()

if __name__=='__main__':
    torch.set_num_threads(1)
    t0=time.perf_counter()
    testing=sys.argv[1]=='verify'
    block=0 if testing else int(sys.argv[1])
    assert 0<=block<4
    total=32 if testing else 8192
    if not testing:
        assert state_step(40000)>=block*10000
        if block>0:assert state_step(10000)==10000
        if state_step(40000)>=(block+1)*10000 and state_step(10000)==10000:
            print('Already finished',block)
            sys.exit(0)
    old=[r['sha256'] for r in csv.DictReader((BASE/'manifest.csv').open())]
    draws=schedule(total)
    sub=draws[:40] if testing else draws[block*10000:(block+1)*10000]
    z,order,ptr,idx=size_info(sub,total)
    bank=allocate((idx[-1],97),np.float16)
    lut=allocate((len(z),28,28),np.int32)
    targets=allocate((len(z),64,64),np.float16)
    av=allocate((total,97),np.float64)
    sq=allocate((total,97),np.float64)
    print('block',block,'GB',(bank.nbytes+lut.nbytes+targets.nbytes)/1e9,'start',flush=True)
    manifest=[]
    with mp.get_context('fork').Pool(4) as pool:
        for j,res in enumerate(pool.imap(sim,range(total),chunksize=2)):
            manifest.append(res)
            if j<2 or (j+1)%512==0:print('rendered',j+1,round(time.perf_counter()-t0,2),flush=True)
    data=torch.from_numpy(bank)
    stats_path=D/'stats8192.pt'
    if block==0:
        n=total*144**2
        v=torch.from_numpy(av.sum(0));q=torch.from_numpy(sq.sum(0))
        mu=((v/n).float()[:,None,None]+bg)[None]
        sd=((q-v.square()/n)/(n-1)).clamp_min(1e-10).sqrt().float()[None,:,None,None]
        if not testing:
            torch.save((mu,sd),stats_path)
            with (D/'manifest8192.csv').open('w') as f:
                w=csv.writer(f);w.writerow(['index','family','sha256']);w.writerows(manifest)
    else:
        mu,sd=torch.load(stats_path,weights_only=True)
        assert [r[2] for r in manifest]==[r['sha256'] for r in csv.DictReader((D/'manifest8192.csv').open())]
    print('rendering complete',float(mu.mean()),float(sd.mean()),flush=True)
    if testing:
        from direct import Transformer
        model=Transformer()
        model.mu.copy_(mu);model.scale.copy_(sd)
        for j in [0,16,39]:
            x,y=cache_batch(j);assert x.is_contiguous(memory_format=torch.channels_last)
            pred=model(x)[:,0,24:-24,24:-24]
            assert pred.shape==y.shape and pred.isfinite().all()
        print('Verified exact cache and training input')
    else:
        torch.set_num_threads(3)
        for steps in ([10000,40000] if block==0 else [40000]):
            tr=Train(total,steps,mu,sd,draws)
            while tr.t<(block+1)*10000:
                tr.step(*cache_batch(tr.t-block*10000))
        print('completed block',block,'wall',time.perf_counter()-t0,flush=True)
