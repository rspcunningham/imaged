from sets import *
import time,csv
KEYS=['point','local']
def train(cmd,signals,targets,coords):
    steps,bs,side,threads,tag=cmd.split()
    steps,bs,side,threads=map(int,(steps,bs,side,threads))
    torch.set_num_threads(threads)
    seed=481903
    raw=(offset+.01).sqrt()
    rng=np.random.default_rng(seed)
    counts=np.zeros(len(signals),dtype=int)
    nets={}
    for name in KEYS:
        torch.manual_seed(seed)
        net=Continuous(name)
        opt=torch.optim.AdamW(net.parameters(),lr=.0018,weight_decay=.0001,foreach=True)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=steps,eta_min=.00012)
        nets[name]=(net,opt,sched)
        print(name,sum(p.numel() for p in net.parameters()),flush=True)
    d=D/tag;d.mkdir(exist_ok=True)
    (d/'config.txt').write_text(cmd)
    start=time.time()
    log=open(d/'train.csv','w',buffering=1)
    writer=csv.writer(log);writer.writerow(['step','seconds','nseen']+KEYS)
    bucket=[]
    for step in range(1,steps+1):
        n=int(rng.choice([49,65,81,97,97]))
        ids=rng.integers(len(signals),size=bs)
        np.add.at(counts,ids,1)
        loc=rng.integers(145-side,size=(bs,2))
        # Reuse exactly the 20×20 crops in the original experiment, with one true extra pixel each side.
        def fetch(i,y,x):
            if min(x,y)>0 and max(y,x)+side<144:return signals[i,:,y-1:y+side+1,x-1:x+side+1]
            ys=(torch.arange(side+2)+int(y)-1)%144
            xs=(torch.arange(side+2)+int(x)-1)%144
            return signals[i][:,ys[:,None],xs]
        X=torch.stack([fetch(i,y,x) for i,(y,x) in zip(ids,loc)]).float()+raw
        T=torch.stack([targets[i,4*y+16:4*(y+side)-16,4*x+16:4*(x+side)-16] for i,(y,x) in zip(ids,loc)]).float()
        K=coords[ids]
        if n<97:
            sub=torch.from_numpy(np.r_[0,rng.choice(np.arange(1,97),n-1,replace=False)])
            X=X.index_select(1,sub)
            K=K.index_select(1,sub)
        losses=[]
        for name,(net,opt,sched) in nets.items():
            opt.zero_grad(set_to_none=True)
            loss=(net(X,K)-T).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),.15)
            opt.step();sched.step()
            losses.append(loss.item())
        bucket.append(losses)
        if step in [1,10,25,50,100] or step%100==0 or step==steps:
            score=np.sqrt(np.mean(bucket,axis=0))
            assert np.isfinite(score).all()
            row=[step,round(time.time()-start,2),int((counts>0).sum()),*np.round(score,6).tolist()]
            print(*row,flush=True);writer.writerow(row)
            bucket=[]
        if step%1000==0 or step==steps:
            for name,(net,opt,sched) in nets.items():
                torch.save(net.state_dict(),d/'save.tmp')
                (d/'save.tmp').replace(d/(name+'.pt'))
            (d/'step').write_text(str(step))
    np.savetxt(d/'counts.csv',counts,fmt='%d')
    log.close()
    if steps==10000:
        assert np.array_equal(counts,np.loadtxt(D/'prior/counts.csv'))
if __name__=='__main__':
    torch.set_num_threads(1)
    train('20 4 20 1 quick',torch.zeros(4,97,144,144).half(),torch.ones(4,576,576).half()*.6,K0[None].repeat(4,1,1))
