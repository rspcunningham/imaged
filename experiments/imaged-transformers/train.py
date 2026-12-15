from net import *
from patchgrad import PatchModel
import os,time,sys,csv
from pathlib import Path
CACHE=Path(os.getenv('IT_CACHE','/tmp/imaged-transformer-v1'))
SEED=7351
def run(mode,steps,bs,threads,smoke=False):
    torch.set_num_threads(threads)
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED+1)
    loader=np.load(CACHE/'patches.npy',mmap_mode='r').reshape(-1,161,24,24)
    if smoke:loader=loader[:480]
    else:
        assert len(loader)==12288 and sum(1 for line in (D/'bank.csv').open())==2049
    model=Corrector().to(memory_format=torch.channels_last)
    print(mode,steps,bs,threads,sum(p.numel() for p in model.parameters()),len(loader),flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=.00155,weight_decay=.0001)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=steps,eta_min=.00006)
    patch=PatchModel()
    freq=spectrum(96)
    std,mu=back.scale,back.mu
    cal=[]
    ids=[]
    for _ in range(math.ceil(steps*bs/len(loader))):
        ids.extend(rng.permutation(len(loader)))
    ids=np.asarray(ids[:bs*steps]).reshape(steps,bs)
    print('distinct samples',len(set(ids.ravel())),'different scenes',len(set(ids.ravel()//6)))
    def mse(x):
        return (x[:,:,4:-4,4:-4]-truth[:,:,4:-4,4:-4]).square().mean()
    losses=[]
    start=time.monotonic()
    path=D/(('smoke_' if smoke else '')+mode)
    with path.with_suffix('.csv').open('w',buffering=1) as f:
        row=csv.writer(f);row.writerow(['step','train_loss','cnn_mse','output_mse','time'])
        for step,ix in enumerate(ids,1):
            batch=torch.from_numpy(loader[ix]).float()
            c,g0,gi,obs,truth=batch.split([16,16,16,97,16],1)
            y=(std*obs+mu).contiguous()
            _,gp=patch.gradient(c,y)
            def feedback(x):
                return g0+(patch.gradient(x,y)[1]-gp)
            h=model.condition(c,g0,gi,obs)
            opt.zero_grad(set_to_none=True)
            if mode=='iter':
                x=c
                loss=0
                for t in range(T,0,-1):
                    g=g0 if t==T else feedback(x)
                    x=transform(model,mode,x,c,g,h,torch.full((bs,),t))
                    loss=loss+mse(x)*(T+1-t)/(T*(T+1)/2)
            else:
                lev=torch.randint(1,T+1,(bs,))
                a=c+degrade_diff(truth-c,lev,freq)
                x=transform(model,mode,a,c,feedback(a),h,lev)
                loss=mse(x)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),.2,error_if_nonfinite=True)
            opt.step()
            sch.step()
            losses.append([float(loss.detach()),float(mse(c)),float(mse(x.detach()))])
            if step%50==0 or step in [1,5,10,20,steps]:
                L=np.array(losses).mean(0);losses=[]
                tm=time.monotonic()-start
                row.writerow([step,*L,tm])
                if step<25 or step%200==0 or step==steps:print(mode,step,'loss %.6g cnn %.6g pred %.6g, sec %.2f'%(*L,tm),flush=True)
            if not smoke and (step%400==0 or step==steps):
                torch.save(dict(model=model.state_dict(),mode=mode,updates=step,bs=bs,seed=SEED),path.with_suffix('.tmp'))
                path.with_suffix('.tmp').replace(path.with_suffix('.pt'))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),len(sys.argv)>5)
