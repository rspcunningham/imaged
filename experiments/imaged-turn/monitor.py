"""Independent progress monitor. Training length is fixed in advance."""
from evaluate import *
from diskpairs import draw
@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    panels=[]
    for i in range(24):
        seed=210000+i
        s=setup_pair(seed)
        panels.append([turn(s,0),turn(s,45),draw(seed,np.deg2rad(45),24)[:3]])
    batches=[]
    for j in range(3):
        for i in range(0,24,3):
            px,pk,pt=map(np.stack,zip(*[p[j] for p in panels[i:i+3]]))
            batches.append((j,(torch.from_numpy(np.repeat(px,2,axis=0))+.01).sqrt(),torch.from_numpy(pk.reshape(-1,97,2)),pt))
    rows=[]
    for step in (512,1024,1536,2048):
        for a in 'LTVPRUO':
            path=OUT/(a+('_'+str(step) if step<2048 else '')+'.pt')
            while not path.exists():time.sleep(3)
            net=ch.Continuous('point')
            net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            net.eval()
            rec=[[] for _ in range(3)]
            for j,x,k,t in batches:
                out=prior.inner(net,x,k).clamp(0,1).numpy()
                for n,truth0 in enumerate(t):
                    rec[j].append(prior.compare(out[n*2:n*2+2],truth0))
            r=dict(model=a,step=step)
            for tag,g in zip(['fixed0','fixed45','disk45'],rec):
                r[tag]=sum(v['projection'] for v in g)/sum(v['blind_mse'] for v in g)
            rows.append(r);write('monitor',rows)
            print(step,a,*(round(100*r[key],2) for key in ['fixed0','fixed45','disk45']),flush=True)
if __name__=='__main__':run()
