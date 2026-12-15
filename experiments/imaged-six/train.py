"""Train six independent 1x1 continuous-coordinate regressors from one initialization."""
from design import *
from sets import Continuous,torch
import multiprocessing as mp
from torch.nn.utils import clip_grad_norm_
def checksum(v):
    h=hashlib.sha256()
    for x in v:h.update(np.ascontiguousarray(x).data)
    return h.hexdigest()
def batch(j,t,step,X,T,K,Z,order):
    i=order[step]
    r=step//(N//B)
    x=torch.from_numpy(X[3*t+j,i,r]).float()+torch.from_numpy(Z[i,j,:,None,None])
    y=torch.from_numpy(T[t,i,r])
    k=torch.from_numpy(K[i,j])
    return x,k,y

def fit(arm,X,T,K,Z,order,iters=STEPS,dest=RES):
    torch.set_num_threads(1); torch.manual_seed(SEED)
    net=Continuous('point')
    j=ARMS.index(arm)%3
    t=ARMS.index(arm)//3
    start_hash=checksum(p.detach().numpy() for p in net.state_dict().values())
    parameters=sum(p.numel() for p in net.parameters());assert parameters==104984
    opt=torch.optim.AdamW(net.parameters(),lr=.0018,weight_decay=.0001,foreach=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=iters,eta_min=.00012)
    target_digest=hashlib.sha256()
    begin=time.monotonic()
    errors=[];grad=[];n=T.shape[1]
    with (dest/(arm+'_training.csv')).open('w',buffering=1) as f:
        w=csv.writer(f)
        w.writerow(['step','observations','seconds','rmse','grad_norm','clipped','lr'])
        for step in range(iters):
            x,k,y=batch(j,t,step,X,T,K,Z,order)
            target_digest.update(y.numpy().data)
            opt.zero_grad(set_to_none=True)
            pred=net(x,k)
            assert pred.shape==y.shape==(4,32,32)
            loss=(pred-y).square().mean()
            loss.backward()
            g=clip_grad_norm_(net.parameters(),.15,error_if_nonfinite=True)
            opt.step();sched.step()
            errors.append(loss.item());grad.append(g.item())
            nstep=step+1
            if nstep in [1,16,64] or nstep%128==0 or nstep==iters:
                row=[nstep,len(grad)*B,round(time.monotonic()-begin,2),np.sqrt(np.mean(errors)),np.mean(grad),np.mean(np.asarray(grad)>.15),sched.get_last_lr()[0]]
                w.writerow(row)
                if nstep in [1,64] or nstep%512==0 or nstep==iters:print(arm,nstep,row[2],round(row[3],5),flush=True)
                errors=[];grad=[]
            if nstep%2048==0 or nstep==iters:
                fn=(arm if nstep==iters else arm+'_'+str(nstep))+'.pt'
                torch.save(net.state_dict(),dest/(fn+'.part'))
                (dest/(fn+'.part')).replace(dest/fn)
    facts=dict(arm=arm,steps=iters,seed=SEED,init=start_hash,parameters=parameters,
        targets=target_digest.hexdigest(),order=checksum([order]),lights=checksum([K[:,j],Z[:,j]]),
        weights=sha(dest/(arm+'.pt')))
    (dest/(arm+'.json')).write_text(json.dumps(facts,indent=2))

def verify(dest,steps):
    config=[json.loads((dest/(a+'.json')).read_text()) for a in ARMS]
    for item in config:
        assert item['steps']==steps and item['weights']==sha(dest/(item['arm']+'.pt'))
    for field,num in [('targets',2),('lights',3),('init',1),('order',1),('weights',6)]:
        assert len(set(z[field] for z in config))==num
    for i in range(3):
        assert config[i]['lights']==config[i+3]['lights']
        for t in (0,3):assert config[t+i]['targets']==config[t]['targets']
    print('Verified initialization, pairing, target bytes, order, layouts, and six weights.',flush=True)

def go(X,T,K,Z,order):
    assert (order==schedule()[0]).all()
    for ids in order.reshape((REPS,N)):assert np.array_equal(np.sort(ids),np.arange(N))
    np.testing.assert_allclose(np.linalg.norm(K[:,0],axis=-1),np.linalg.norm(K[:,1],axis=-1),atol=1e-6)
    assert (K[:,:,0]==0).all()
    assert np.array_equal(Z[:,0],Z[:,1])
    assert (np.linalg.norm(K[:,:,1:],axis=-1)>0).all()
    ctx=mp.get_context('fork')
    workers=[ctx.Process(target=fit,args=(a,X,T,K,Z,order)) for a in ARMS]
    for w in workers:w.start()
    for w in workers:w.join()
    assert all(w.exitcode==0 for w in workers)
    verify(RES,STEPS)
if __name__=='__main__':
    torch.set_num_threads(1)
    n=4
    g=np.random.default_rng(4)
    x=(g.random((6,n,1,97,18,18),dtype='f')*.1).astype('e')
    t=g.random((2,n,1,32,32),dtype='f')
    k=g.random((n,3,97,2),dtype='f')*.15
    k[:,:,0]=0
    z=np.full((n,3,97),.11,'f')
    nsteps=8
    order=np.tile(np.arange(4),(nsteps,1))
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as tmp:
        for a in ARMS:fit(a,x,t,k,z,order,nsteps,Path(tmp))
        verify(Path(tmp),nsteps)
