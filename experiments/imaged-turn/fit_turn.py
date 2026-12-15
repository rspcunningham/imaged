"""Ordinary-only continuation and a matched 2 x 2 on the F checkpoint."""
from base import *
import torch,multiprocessing as mp
ALL_RUNS=list('FOPLRTUV')
from sets import Continuous
from challenge import inner
def losses(out,y,weight):
    error=out-y
    diff=(error[4::2]-error[5::2]).square().mean()
    main=error.square().mean()
    return main+weight/4*diff,main,error[:4].square().mean(),error[4:].square().mean(),diff
def check():
    torch.manual_seed(980)
    x=torch.randn(8,24,24,requires_grad=True);y=torch.randn_like(x)
    for w in (0,4):
        loss=losses(x,y,w)[0]
        exp=(x-y).square().mean()+w/8*sum(((x[j]-x[j+1])-(y[j]-y[j+1])).square().mean() for j in (4,6))
        torch.testing.assert_close(loss,exp)
        torch.testing.assert_close(torch.autograd.grad(loss,x)[0],torch.autograd.grad(exp,x)[0])
    print('verified gradient and scale')
def worker(arm,images,coords,targets,orders,px,pk,pt):
    torch.set_num_threads(1);torch.manual_seed(85020)
    net=Continuous('point')
    net.load_state_dict(torch.load(INITIAL,map_location='cpu',weights_only=True))
    net.train()
    assert sum(p.numel() for p in net.parameters())==104984
    optim=torch.optim.AdamW(net.parameters(),lr=.00085,weight_decay=.0001,foreach=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=STEPS,eta_min=.00008)
    mode=int(arm in 'RT');weight=4 if arm in 'LTV' else 0
    allhash=hashlib.sha256();halfhash=hashlib.sha256();begin=time.time()
    rows=[];block=[]
    for s in range(STEPS):
        def get(which):
            r=s//256+which*8
            idx=orders[which,s]
            return images[idx,r],coords[idx],targets[idx,r]
        ordinary=get(0)
        if arm=='O':
            rest=get(1)
        else:
            ix=slice(s*2,s*2+2)
            rest=(np.repeat(px[mode,ix],2,axis=0),pk[mode,ix].reshape(4,97,2),pt[mode,ix].reshape(4,24,24))
        for part in ordinary:halfhash.update(part.data)
        x,k,y=[torch.from_numpy(np.concatenate([a,b])) for a,b in zip(ordinary,rest)]
        for v in (x,k,y):allhash.update(v.numpy().data)
        assert x.shape==(8,97,18,18) and y.shape==(8,24,24)
        if arm!='O':
            assert torch.equal(x[4::2],x[5::2])
            assert torch.max(abs(k[4::2].norm(dim=-1)-k[5::2].norm(dim=-1)))<1e-7
        optim.zero_grad(set_to_none=True)
        out=inner(net,x,k)
        assert out.shape==y.shape
        scores=losses(out,y,weight)
        scores[0].backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),.15,error_if_nonfinite=True)
        optim.step();sched.step()
        block.append([v.item() for v in scores]+[norm.item()])
        if s==0 or (s+1)%64==0 or s+1==STEPS:
            data=np.array(block)
            assert np.isfinite(data).all()
            obj,main,ordrm,other,diff,gn=data.mean(0)
            row=dict(model=arm,step=s+1,seconds=round(time.time()-begin,2),n=len(block),loss=obj,mse=main,ordinary_rmse=ordrm**.5,second_rmse=other**.5,difference_rmse=(diff**.5 if arm!='O' else ''),grad=gn,clip=(data[:,-1]>.15).mean(),common=halfhash.hexdigest(),all_inputs=allhash.hexdigest())
            rows.append(row);block=[];write(arm+'_train',rows)
            print(arm,s+1,row['seconds'],round(ordrm**.5,5),round(diff**.5,5) if arm!='O' else '',flush=True)
        if (s+1)%512==0 or s+1==STEPS:
            name=arm+('_'+str(s+1) if s+1<STEPS else '')+'.pt'
            torch.save(net.state_dict(),OUT/(name+'.part'))
            (OUT/(name+'.part')).replace(OUT/name)
def verify():
    logs={a:list(csv.DictReader((OUT/(a+'_train.csv')).open())) for a in ALL_RUNS[1:]}
    assert all(int(log[-1]['step'])==STEPS for log in logs.values())
    assert len({log[-1]['common'] for log in logs.values()})==1
    assert len({log[0]['ordinary_rmse'] for log in logs.values()})==1
    for a,b in [('P','L'),('R','T'),('U','V')]:
        assert logs[a][-1]['all_inputs']==logs[b][-1]['all_inputs']
        assert logs[a][0]['mse']==logs[b][0]['mse'] and logs[a][0]['loss']<logs[b][0]['loss']
    assert len({log[-1]['all_inputs'] for log in logs.values()})==4
    files={a:sha(OUT/(a+'.pt')) for a in ALL_RUNS}
    assert len(set(files.values()))==8 and files['F']==sha(INITIAL)
    (OUT/'manifest.json').write_text(json.dumps(dict(steps=STEPS,weights=files,ordinary=logs['T'][-1]['common'],all_inputs={a:log[-1]['all_inputs'] for a,log in logs.items()}),indent=2))
    print('verified seven continuations')
def disk(i):
    from diskpairs import draw
    x,k,y,info=draw(i,angles[i],18)
    dx[0,i]=np.sqrt(x+.01);dk[0,i]=k;dt[0,i]=y
    assert np.array_equal(dt[0,i],original[1,i])
    return dict(seed=i,angle=np.degrees(angles[i]),changed=info[0],rejections=info[1])
def train(*args):
    global dx,dk,dt,angles,original
    from generate_six import mem
    original=args[-1]
    angles=np.random.default_rng(882015).uniform(-np.pi,np.pi,size=2*STEPS)
    dx,dk,dt=[mem((1,*v.shape[1:]),'f') for v in args[-3:]]
    with mp.get_context('fork').Pool(4) as pool:
        rows=list(pool.imap(disk,range(2*STEPS),chunksize=4))
    write('disk_training',rows)
    print('verified all disk pair targets and frames',time.ctime(),flush=True)
    check()
    (OUT/'F.pt').write_bytes(INITIAL.read_bytes())
    ctx=mp.get_context('fork')
    jobs=[ctx.Process(target=worker,args=(a,*args)) for a in 'TLRPO']
    jobs += [ctx.Process(target=worker,args=(a,*args[:4],dx,dk,dt)) for a in 'VU']
    for j in jobs:j.start()
    for j in jobs:j.join()
    assert all(j.exitcode==0 for j in jobs)
    verify()
if __name__=='__main__':check()
