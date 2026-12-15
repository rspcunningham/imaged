"""Frozen Q instrumentation. No changes to the original forward path."""
import sys,time,hashlib,json,os
from pathlib import Path
import multiprocessing as mp
ROOT=Path(__file__).resolve().parent
QUAD=ROOT.parent/'imaged-quad'
sys.path.insert(0,str(QUAD))
from quadratic import load_arm
from pairs import setup_pair, camera, truth, H
from diskpairs import draw
from challenge import inner
import torch
import torch.nn.functional as F
import numpy as np
torch.set_num_threads(1)
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
WEIGHT=QUAD/'results/Q.pt'
def check():
    assert hashlib.sha256(WEIGHT.read_bytes()).hexdigest()==json.loads((QUAD/'results/manifest.json').read_text())['weights']['Q']
check()

# Closed-form reference. The camera pixels, light set and per-channel radii agree
# exactly within each symmetric pair. A and B are always assigned to the same split.
def sample(i,ang,n,disk=False):
    s=setup_pair(i)
    a=np.deg2rad(ang)
    r=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
    for key in ('refs','high','k'):s[key]=s[key]@r
    if disk:
        x,k,t,_=draw(i,a,n)
    else:
        x=camera(s,0,n)
        assert np.array_equal(x,camera(s,1,n))
        k=s['k'].astype('f')/H
        t=np.stack([truth(s,j,n)[24:-24,24:-24] for j in (0,1)])
        assert set(map(tuple,k[0]))==set(map(tuple,k[1]))
        if ang==45:assert np.array_equal(abs(k[0]),abs(k[1]))
    # The fine component is used for scoring only. Targets used to fit probes
    # are complete images, not this decomposition.
    step=2*np.pi/(4*H)*np.arange(24,n*4-24)
    phase=s['phases'][:2]+s['phases'][2]
    q=s['high']
    fine=s['detail_amp']*np.cos(phase[:,None,None]+q[:,1,None,None]*step[None,:,None]+q[:,0,None,None]*step[None,None,:])
    assert np.max(abs((t[0]-t[1])-(fine[0]-fine[1])))<2e-7
    return x,k,t,fine.astype('f')

def getnet():
    net=load_arm('Q')
    assert not any(p.requires_grad for p in net.parameters())
    return net

@torch.no_grad()
def features(net,x,k,verify=False):
    # Keep the exact activations at the inputs and outputs of spatial attention.
    hooks=[]
    cache={}
    def tap(name):
        def hook(mod,args,out):cache[name]=out
        return hook
    def inlet(mod,args):cache['pool']=args[0]
    hooks.extend([net.spatial.register_forward_pre_hook(inlet),net.geo.register_forward_hook(tap('geo')),
        net.spatial[0].register_forward_hook(tap('b1')),net.spatial[1].register_forward_hook(tap('b2'))])
    pred=inner(net,x,k).clamp(0,1)
    for h in hooks:h.remove()
    # Expand exactly the two matrix multiplications that sum over lights, without
    # allocating an [N,97,H,W,64] array. Compute the diagonal of the per-token
    # second moment by expanding (A*u+B*feat)^2 into its three terms.
    z=cache['pool']
    b,h,w,_=z.shape
    n=k.shape[1]
    rad=k.norm(dim=-1,keepdim=True)
    s=x[:,:,2:-2,2:-2]
    ctr=s[torch.arange(b),rad[:,:,0].argmin(1)].reshape(b,h*w,1)
    dark=torch.sigmoid((rad-.118)*95)
    mu=(1-dark)*.50+dark*(.109+.03*torch.exp(-((rad-.148)/.064)**2))
    sd=(1-dark)*.15+dark*(.018+.026*torch.exp(-((rad-.14)/.062)**2))
    u=((s-mu.unsqueeze(-1))/sd.unsqueeze(-1)).reshape(b,n,h*w)
    feat=F.silu(net.encoder(u.reshape(b*n,1,h,w))).view(b,n,4,h*w).permute(0,2,1,3)
    f=cache['geo']
    def key(y):return F.linear(y,net.query).transpose(1,2).unsqueeze(-1)
    def value(layer):return layer(f).reshape(b,n,4,16).permute(0,2,3,1)
    k0,k1=net.keys(f).chunk(2,-1)
    logits=key(k0)+key(k1)*u[:,None]+key(net.feature_keys(f))*feat
    weight=logits.transpose(-1,-2).contiguous().softmax(-1).transpose(-1,-2)
    l,r=weight*u[:,None],weight*feat
    a,d=value(net.values),value(net.feature_values)
    def reshape(v):return v.reshape(b,64,h*w).transpose(1,2).reshape(b,h,w,64)
    other=net.coverage(f.mean(1))[:,None]+net.central((ctr-.5)/.15)*.32
    recombined=reshape(a@l+d@r)*97**.5+other.reshape(b,h,w,-1)
    err=(z-recombined).abs().max().item()
    assert err<1e-5,err
    m2=reshape(a.square()@l.square()+d.square()@r.square()+2*(a*d)@(l*r))*97
    # Extra diagnostic with known metadata available at the per-light boundary.
    q=(2*(4*k[:,:,0])*(4*k[:,:,1]))[:,None,None,:]
    cross=reshape((a*q)@l+(d*q)@r)*97**.5
    if verify:
        c=(a.unsqueeze(-1)*l.unsqueeze(2)+d.unsqueeze(-1)*r.unsqueeze(2))*97**.5
        torch.testing.assert_close(reshape(c.square().sum(-2)),m2,rtol=1e-4,atol=1e-5)
        torch.testing.assert_close(reshape((c*q.unsqueeze(-1)).sum(-2)),cross,rtol=1e-4,atol=1e-5)
    # The centre measurement is constant in this paired family. Later use the same
    # known coarse skip connection in every readout to match the original model.
    base=(ctr[:,0,0].square()-.04).clamp_min(0).sqrt()
    assert (ctr-ctr[:,0:1]).abs().max()<1e-6
    return dict(pool=z,b1=cache['b1'],b2=cache['b2'],second=m2,cross=cross,base=base,pred=pred),err

# Angles 0 and 45 are equally common in training. Unseen angles and a new
# arrangement of light directions are kept exclusively for transfer tests.
def specs():
    rng=np.random.default_rng(17071)
    train=list(zip(range(500000,504096),rng.permutation([0,45]*2048).tolist(),[False]*4096))
    test=[(i,deg,False) for deg in (0,45) for i in range(510000,510256)]
    test.extend((i,45,False) for i in range(100000,100128))
    test.extend((i,45,True) for i in range(510000,510256))
    test.extend((i,deg,False) for deg in (40,50,22.5) for i in range(510000,510128))
    return train,test

def build(data,n):
    global tasks,storage
    tasks=data
    count=len(tasks)
    storage={}
    for key,size in [('pool',n-4),('second',n-4),('cross',n-4),('b1',n-8),('b2',n-12)]:
        storage[key]=torch.empty(count,2,size,size,64)
    for key in ('pred','target','fine'):
        storage[key]=torch.empty(count,2,4*(n-12),4*(n-12))
    storage['base']=torch.empty(count,2)
    # Use RAM-backed shared arrays in the parent. Empty tensors use the shared
    # multiprocessing allocator only while populating the feature bank.
    import ctypes
    for k,v in storage.items():
        buf=mp.RawArray(ctypes.c_float,v.numel())
        storage[k]=torch.frombuffer(buf,dtype=torch.float32).view_as(v)
    print('building',count,n,round(sum(x.numel()*4 for x in storage.values())/1e9,3),'GB',flush=True)
    start=time.monotonic()
    with mp.get_context('fork').Pool(4,initializer=init_net) as pool:
        e=0.
        for i,err in enumerate(pool.imap(worker,range(0,count,4))):
            e=max(e,err)
            if i%128==127:print('extracted',4*(i+1),round(time.monotonic()-start,2),flush=True)
    print('done',count,'maximum reconstruction discrepancy',e,round(time.monotonic()-start,2),flush=True)
    return storage
def init_net():
    global net
    net=getnet()
def worker(i):
    n=storage['pool'].shape[2]+4
    batch=tasks[i:i+4]
    xx,kk,tt,ff=map(np.stack,zip(*(sample(seed,deg,n,disk) for seed,deg,disk in batch)))
    x=torch.from_numpy(xx).repeat_interleave(2,dim=0).add_(.01).sqrt_()
    k=torch.from_numpy(kk).flatten(0,1)
    vals,err=features(net,x,k,i==0)
    vals.update(target=torch.from_numpy(tt).flatten(0,1),fine=torch.from_numpy(ff).flatten(0,1))
    for key,x in vals.items(): storage[key][i:i+4].copy_(x.unflatten(0,(-1,2)))
    return err
