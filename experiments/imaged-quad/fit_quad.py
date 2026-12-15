from base import *
import torch,multiprocessing as mp
from quadratic import new,check_model
from challenge import compare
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
    net=new(arm)
    net.train()
    assert sum(p.numel() for p in net.parameters())==105112
    optim=torch.optim.AdamW(net.parameters(),lr=.00085,weight_decay=.0001,foreach=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=STEPS,eta_min=.00008)
    mode=int(arm=='Q');weight=4 if arm!='N' else 0
    allhash=hashlib.sha256();halfhash=hashlib.sha256();begin=time.time()
    rows=[];block=[]; val=[]
    for s in range(STEPS):
        def get(which):
            r=s//256+which*8
            idx=orders[which,s]
            return images[idx,r],coords[idx],targets[idx,r]
        ordinary=get(0)
        ix=slice(s*2,s*2+2)
        rest=(np.repeat(px[mode,ix],2,axis=0),pk[mode,ix].reshape(4,97,2),pt[mode,ix].reshape(4,24,24))
        for part in ordinary:halfhash.update(part.data)
        x,k,y=[torch.from_numpy(np.concatenate([a,b])) for a,b in zip(ordinary,rest)]
        for v in (x,k,y):allhash.update(v.numpy().data)
        assert x.shape==(8,97,18,18) and y.shape==(8,24,24)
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
            row=dict(model=arm,step=s+1,seconds=round(time.time()-begin,2),n=len(block),loss=obj,mse=main,ordinary_rmse=ordrm**.5,second_rmse=other**.5,difference_rmse=diff**.5,grad=gn,clip=(data[:,-1]>.15).mean(),common=halfhash.hexdigest(),all_inputs=allhash.hexdigest())
            rows.append(row);block=[];write(arm+'_train',rows)
            print(arm,s+1,row['seconds'],round(ordrm**.5,5),round(diff**.5,5),flush=True)
        if (s+1)%512==0:
            record=monitor(net,arm,s+1)
            val.append(record)
            write(arm+'_monitor',val)
            print('Monitor',record,flush=True)
    name=arm+'.pt'
    torch.save(net.state_dict(),OUT/(name+'.part'))
    (OUT/(name+'.part')).replace(OUT/name)
@torch.inference_mode()
def monitor(net,a,step):
    from pairs import setup_pair
    from diskpairs import draw
    from evaluate import turn
    net.eval()
    ans=dict(arm=a,step=step)
    for j,key in enumerate(['fixed0','fixed45','disk45']):
        vals=[]
        for start in range(210000,210024,3):
            data=[(turn(setup_pair(seed),j*45) if j<2 else draw(seed,np.deg2rad(45),24)[:3]) for seed in range(start,start+3)]
            xx,kk,yy=map(np.stack,zip(*data))
            x=(torch.from_numpy(np.repeat(xx,2,axis=0))+.01).sqrt()
            k=torch.from_numpy(kk.reshape(-1,97,2))
            out=inner(net,x,k).clamp(0,1).numpy()
            vals.extend(compare(out[i*2:i*2+2],target) for i,target in enumerate(yy))
        ans[key]=sum(v['projection'] for v in vals)/sum(v['blind_mse'] for v in vals)
    net.train()
    return ans
def verify():
    weights={}
    for a,b in MATCH.items():
        rows=list(csv.DictReader((OUT/(a+'_train.csv')).open()))
        old=list(csv.DictReader((PREVOUT/(b+'_train.csv')).open()))
        assert int(rows[-1]['step'])==STEPS and rows[-1]['all_inputs']==OLD['all_inputs'][b]
        assert rows[-1]['common']==OLD['ordinary']
        assert all(rows[0][k]==old[0][k] for k in ('mse','loss','difference_rmse','ordinary_rmse'))
        weights[a]=sha(path(a))
    assert len(set(weights.values()))==len(NEW)
    for n in ('train_pairs','disk_training','scenes'):
        assert sha(OUT/(n+'.csv'))==sha(PREVOUT/(n+'.csv'))
    data=dict(steps=STEPS,weights=weights,controls=MATCH,initial=sha(INITIAL),inputs={a:OLD['all_inputs'][b] for a,b in MATCH.items()})
    target=OUT/'manifest.json'
    if target.exists():assert json.loads(target.read_text())==data
    else:target.write_text(json.dumps(data,indent=2))
    print('Verified batch hashes, initial errors, all four final weights and generation records.')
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
    check_model()
    ctx=mp.get_context('fork')
    jobs=[ctx.Process(target=worker,args=(a,*args)) for a in 'Q']
    jobs += [ctx.Process(target=worker,args=(a,*args[:4],dx,dk,dt)) for a in 'DAN']
    for j in jobs:j.start()
    for j in jobs:j.join()
    assert all(j.exitcode==0 for j in jobs)
    verify()
if __name__=='__main__':check()
