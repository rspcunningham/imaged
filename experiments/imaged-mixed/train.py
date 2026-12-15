"""Two architectures, one matched continuation, two loss functions."""
from common import *
import challenge as orig
from pairs import pair
import multiprocessing as mp
import torch
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

def get_model(kind):
    path=orig.weights(kind)
    if kind=='alt':assert sha(path)==(DIR/'results/alt.sha256').read_text().split()[0]
    return orig.model(kind)

def losses(pred,truth,weight):
    # 4 ordinary, A1, B1, A2, B2. Divide the sum of eight errors
    # plus lambda times the sum of two difference errors by eight.
    err=pred-truth
    ordinary=err[:4].square().mean()
    paired=err[4:].square().mean()
    diff=(err[4::2]-err[5::2]).square().mean()
    total=.5*(ordinary+paired)+(weight/4)*diff
    return total,ordinary,paired,diff

def check():
    g=torch.Generator().manual_seed(1241)
    x=torch.randn(8,24,24,generator=g,requires_grad=True)
    y=torch.randn(8,24,24,generator=g)
    for lam in (0,4):
        objective=losses(x,y,lam)[0]
        mse=(x-y).square().mean()
        ref=mse+lam/8*sum(((x[i]-x[i+1])-(y[i]-y[i+1])).square().mean() for i in [4,6])
        torch.testing.assert_close(objective,ref)
        odd=((x[4::2]-x[5::2])-(y[4::2]-y[5::2]))*.5
        even=((x[4::2]+x[5::2])-(y[4::2]+y[5::2]))*.5
        form=.5*((x[:4]-y[:4]).square().mean()+even.square().mean()+(1+2*lam)*odd.square().mean())
        torch.testing.assert_close(objective,form)
        torch.testing.assert_close(torch.autograd.grad(objective,x)[0],torch.autograd.grad(ref,x)[0])
    print('Verified difference-loss scale, common/difference decomposition, gradients.',flush=True)

@torch.inference_mode()
def validate(net,validation):
    # Independently generated tracking set never enters the loss or checkpoint choices.
    obs=[]
    net.eval()
    for x,k,t in validation:
        out=orig.inner(net,x,k).clamp(0,1).numpy()
        for i in range(0,len(x),2):
            obs.append(orig.compare(out[i:i+2],t[i:i+2].numpy()))
    net.train()
    def m(metric):return np.mean([d[metric] for d in obs])
    return dict(rmse=np.sqrt(m('mse')),gain=m('projection')/m('blind_mse'),skill=1-m('delta_mse')/m('blind_mse'),choice=m('correct'))

def fit(lam,ordinary,labels,coords,order,steps,threads):
    torch.set_num_threads(threads)
    torch.manual_seed(SEED)
    tag=RES if steps==STEPS else RES/'smoke'
    tag.mkdir(exist_ok=True)
    nets={}
    for name in ('point','alt'):
        net=get_model(name).train()
        opt=AdamW(net.parameters(),lr=.00085,weight_decay=.0001,foreach=True)
        sched=CosineAnnealingLR(opt,T_max=steps,eta_min=.00008)
        nets[name]=(net,opt,sched)
    validation=[orig.batch(range(200000+j,200000+j+4),24) for j in range(0,32,4)] if steps==STEPS else []
    h=hashlib.sha256()
    buckets={key:[] for key in nets}
    logs={key:[] for key in nets}
    snapshots={}
    t0=time.time()
    for step in range(1,steps+1):
        r,s=divmod(step-1,512)
        ids=order[r,4*s:4*s+4]
        xs,ks,ts=orig.batch([2*step-2,2*step-1],18)
        x=torch.cat([torch.from_numpy(ordinary[r,ids]),xs])
        k=torch.cat([torch.from_numpy(coords[ids]),ks])
        t=torch.cat([torch.from_numpy(labels[r,ids]),ts])
        assert x.shape==(8,97,18,18) and k.shape==(8,97,2) and t.shape==(8,24,24)
        assert torch.equal(x[4::2],x[5::2])
        assert torch.equal(k[4::2].square().sum(-1),k[5::2].square().sum(-1))
        for a in (x,k,t):h.update(a.numpy().data)
        for name,(net,opt,sched) in nets.items():
            key=name+str(lam)
            opt.zero_grad(set_to_none=True)
            pred=orig.inner(net,x,k)
            score=losses(pred,t,lam)
            score[0].backward()
            norm=clip_grad_norm_(net.parameters(),.15,error_if_nonfinite=True)
            opt.step();sched.step()
            buckets[name].append([z.item() for z in score]+[norm.item()])
            if step in [1,16,64] or step%128==0 or step==steps:
                data=np.array(buckets[name])
                a,b,c,d,g=data.mean(0)
                row=dict(step=step,n=len(data),seconds=round(time.time()-t0,1),objective=a,ordinary_rmse=b**.5,
                         paired_rmse=c**.5,difference_rmse=d**.5,grad=g,clipped=(data[:,4]>.15).mean(),batch_hash=h.hexdigest())
                assert np.isfinite(data).all()
                logs[name].append(row)
                with (tag/(key+'_train.csv')).open('w') as f:
                    w=csv.DictWriter(f,row.keys());w.writeheader();w.writerows(logs[name])
                buckets[name]=[]
                print(key,step,'seconds',row['seconds'],'ordinary %.5f pair %.5f difference %.5f'%(b**.5,c**.5,d**.5),flush=True)
            if step%512==0 and validation:
                val=dict(step=step,**validate(net,validation))
                snapshots.setdefault(key,[]).append(val)
                store_csv(key+'_validation',snapshots[key])
                print(key,'validation',step,'gain %.4f skill %.4f closest %.4f'%(val['gain'],val['skill'],val['choice']),flush=True)
            if step==steps:
                torch.save(net.state_dict(),tag/(key+'.pt'))
    (tag/f'inputs{lam}.txt').write_text(h.hexdigest())

def experiment(ordinary,labels,coords,order,job):
    check()
    steps=int(job)
    assert steps==STEPS
    assert np.array_equal(np.sort(order,axis=1),np.tile(np.arange(2048),(4,1)))
    # Keep two CPU threads for each matched loss arm. Each arm trains both architectures.
    ctx=mp.get_context('fork')
    workers=[ctx.Process(target=fit,args=(lam,ordinary,labels,coords,order,steps,2)) for lam in (0,4)]
    for w in workers:w.start()
    for w in workers:w.join()
    assert all(w.exitcode==0 for w in workers)
    fp=(RES/'inputs0.txt').read_text()
    assert fp==(RES/'inputs4.txt').read_text()
    checks=dict(input_sha256=fp,steps=steps,seed=SEED,parameters={},source={},weights={})
    for name in ('point','alt'):
        checks['source'][name]=sha(orig.weights(name))
        checks['parameters'][name]=sum(p.numel() for p in get_model(name).parameters())
    for key in ARMS:
        checks['weights'][key]=sha(RES/(key+'.pt'))
    (RES/'manifest.json').write_text(json.dumps(checks,indent=2))
    print('matched training complete',checks,flush=True)
if __name__=='__main__':
    check()
    torch.set_num_threads(1)
    order,loc=batches()
    idx=np.zeros_like(order)
    a=np.zeros((4,1,97,18,18),'f')+.14
    y=np.zeros((4,1,24,24),'f')+.5
    for lam in (0,4):fit(lam,a,y,orig.K0.numpy()[None],idx,2,1)
    for n in ('point','alt'):
        l=[list(csv.DictReader((RES/'smoke'/f'{n}{q}_train.csv').open())) for q in (0,4)]
        for c in ['ordinary_rmse','paired_rmse','difference_rmse','batch_hash']:
            assert l[0][0][c]==l[1][0][c]
        assert sha(RES/'smoke'/f'{n}0.pt')!=sha(RES/'smoke'/f'{n}4.pt')
    print('Identical initial predictions and batches confirmed, different weight updates.')
