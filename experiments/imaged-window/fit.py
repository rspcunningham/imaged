from pathlib import Path
import csv,os,sys,time,hashlib
import numpy as np,torch
from network import Network
D=Path(__file__).resolve().parent
seed=1846
def run(key,signals,targets,bg):
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    folder=D/key
    folder.mkdir(exist_ok=True)
    rng=np.random.default_rng(seed)
    stats=torch.load(D/'base/weights.pt',map_location='cpu',weights_only=True)
    net=Network(key)
    net.mu.copy_(stats['mu']);net.scale.copy_(stats['scale'])
    steps=10000
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0018,weight_decay=.0001)
    anneal=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=steps,eta_min=.00012)
    state=folder/'resume.pt';history=folder/'training.csv'
    start=0;elapsed=0.
    hist=np.zeros(2048,np.int64)
    if state.exists():
        ck=torch.load(state,weights_only=True,map_location='cpu')
        start=ck['step'];elapsed=ck['elapsed']
        net.load_state_dict(ck['model']);optimizer.load_state_dict(ck['opt']);anneal.load_state_dict(ck['lr'])
        history.write_text(''.join(history.read_text().splitlines(True)[:start//100+1]))
        for _ in range(start*10):
            i=rng.integers(2048);rng.integers(117,size=2);hist[i]+=1
        del ck
    else:history.write_text('step,loss_rmse,elapsed,scenes_seen\n')
    t0=time.perf_counter()-elapsed
    print('training',key,'parameters',sum(p.numel() for p in net.parameters()),'start',start,flush=True)
    with history.open('a',buffering=1) as f:
        log=csv.writer(f);bucket=[]
        for step in range(start+1,steps+1):
            xx=[];yy=[]
            for _ in range(10):
                i=rng.integers(2048);y,x=rng.integers(117,size=2)
                hist[i]+=1
                xx.append(signals[i,:,y:y+28,x:x+28])
                yy.append(targets[i,4*y+24:4*y+88,4*x+24:4*x+88])
            batch=(torch.stack(xx).float()+bg).contiguous(memory_format=torch.channels_last)
            target=torch.stack(yy).float()
            optimizer.zero_grad(set_to_none=True)
            pred=net(batch)
            obj=(pred-target).square().mean()
            obj.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),.15)
            optimizer.step();anneal.step()
            bucket.append(obj.item())
            if step%100==0:
                score=np.mean(bucket)**.5
                assert np.isfinite(score)
                row=[step,score,time.perf_counter()-t0,int((hist>0).sum())]
                log.writerow(row)
                if step%500==0 or step==100:print(key,*row,flush=True)
                bucket=[]
            if step%500==0:
                tmp=state.with_suffix('.tmp')
                torch.save(dict(step=step,elapsed=time.perf_counter()-t0,model=net.state_dict(),opt=optimizer.state_dict(),lr=anneal.state_dict()),tmp)
                tmp.replace(state)
    assert np.array_equal(hist,np.loadtxt(D/'base/counts.csv'))
    np.savetxt(folder/'counts.csv',hist,fmt='%d')
    tmp=folder/'final.tmp'
    torch.save(net.state_dict(),tmp);tmp.replace(folder/'weights.pt')
    print(key,'complete',time.perf_counter()-t0,flush=True)
