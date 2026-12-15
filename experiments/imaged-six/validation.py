"""Independent monitoring with 32 paired ordinary/enriched fields and 32 direction pairs."""
from tests import *
def materials():
    g=np.random.default_rng(7923)
    ordinary=[]
    for i in range(32):
        k,c,ab,bg=optics('rotate',980000+i)
        a,p=ch.generate(50000+i)
        y,x=g.integers(145-SIDE,size=2)
        af,_,_=enrich(a,p,50000+i)
        for t,obj in enumerate([a,af]):
            inp=(ch.simulate(obj,p,k,c,ab,bg)[:,y:y+18,x:x+18].contiguous()+.01).sqrt()
            target=torch.from_numpy(obj[4*y+20:4*y+52,4*x+20:4*x+52].copy())
            ordinary.append((inp,k,target))
    views=torch.stack([x[0] for x in ordinary])
    ks=torch.stack([x[1] for x in ordinary])
    targets=torch.stack([x[2] for x in ordinary])
    readings=[turn(setup_pair(200000+i),0) for i in range(32)]
    xi,ki,ti=map(np.stack,zip(*readings))
    px=(torch.from_numpy(np.repeat(xi,2,axis=0))+.01).sqrt()
    pk=torch.from_numpy(ki.reshape(-1,97,2))
    return views,ks,targets,px,pk,ti
@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    x,k,t,px,pk,pt=materials()
    print('Validation ready',time.ctime(),flush=True)
    rows=[]
    for step in [2048,4096,STEPS]:
        for arm in ARMS:
            path=RES/(arm+('' if step==STEPS else '_'+str(step))+'.pt')
            while not path.exists():
                if (ROOT/'last').exists():raise FileNotFoundError(path)
                time.sleep(3)
            net=ch.Continuous('point')
            net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            net.eval().requires_grad_(False)
            pred=torch.cat([net(v,w) for v,w in zip(x.split(4),k.split(4))]).clamp(0,1)
            errors=(pred-t).square().mean((1,2))
            z=torch.cat([prior.inner(net,v,w) for v,w in zip(px.split(4),pk.split(4))]).clamp(0,1).numpy().reshape(32,2,48,48)
            d=pt[:,0]-pt[:,1];resp=z[:,0]-z[:,1]
            row=dict(step=step,model=arm,original=errors[::2].mean().sqrt().item(),enriched=errors[1::2].mean().sqrt().item(),
                 gain=float((resp*d).sum()/(d*d).sum()),skill=float(1-((resp-d)**2).sum()/(d*d).sum()))
            rows.append(row);table('validation',rows);print(row,flush=True)
if __name__=='__main__':run()
