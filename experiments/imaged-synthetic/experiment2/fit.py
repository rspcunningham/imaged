"""Run an amplitude-only, matched physical-start 2 x 2 x 2 comparison."""
from calibrate import *
from measure import metrics,plain,WHITE,Y,X,dark
import csv,sys,json,argparse,os
# Native torch objective averaged over all training pixels and views.
RATES={'sa':(.1,1e-8),'da':(.025,4e-8),'sg':(48*G**2,0.),'dg':(3*G**2,0.)}
KEPT={0,1,5,10,20,25,50,75,100,150,200,300,400,500,600,750,900,1000}
def run(label,steps=1000,engine='torch',root=P/'fits',scale=1.):
    start,code=label.split('_')
    sig=code[0]=='s'
    adam=code[1]=='a'
    lr,eps=RATES[code]
    lr*=scale
    z=init(start)
    v=torch.nn.Parameter(z if sig else z.sigmoid())
    opt=torch.optim.AdamW([v],lr=lr,eps=eps,weight_decay=0.) if adam else torch.optim.SGD([v],lr=lr)
    if engine=='fast':
        from fast import Fast
        backend=Fast()
    t0=time.time()
    folder=root/label
    folder.mkdir(parents=True,exist_ok=True)
    config={'start':start,'method':code,'learning_rate':lr,'eps':eps,'steps':steps,'engine':engine,'scale':scale}
    (folder/'config.json').write_text(json.dumps(config,indent=2))
    with (folder/'trace.csv').open('w',buffering=1) as f:
        for n in range(steps+1):
            opt.zero_grad(set_to_none=True)
            a=v.sigmoid() if sig else v
            if engine=='torch':
                loss=objective(a)
                err=float(loss.detach())
                loss.backward()
            else:
                err,ga=backend(a.detach().numpy()[0])
                a.backward(torch.from_numpy(ga)[None])
            assert np.isfinite(err)
            amp=a.detach().numpy()[0]
            row=dict(step=n,loss=err,**metrics(amp))
            if n==0:
                wr=csv.DictWriter(f,fieldnames=list(row));wr.writeheader()
            wr.writerow(row)
            if n in KEPT:
                np.save(folder/f'{n:04d}.npy',amp)
                if n in (0,5,20,50,100,200,300,400,500,600,750,900,1000):
                    print(label,n,'mse %.6g peak %.4f dark %.4f clear %.4f elapsed %.1fs'%(err,row['halo'],row['dark_rms'],row['clear_2'],time.time()-t0),flush=True)
            if n==steps:break
            opt.step()
            if not sig:
                with torch.no_grad():v.clamp_(0.,1.)
    (folder/'done').touch()
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('runs',nargs='+')
    parser.add_argument('--engine',choices=['fast','torch'],default='torch')
    parser.add_argument('--steps',type=int,default=1000)
    parser.add_argument('--root',type=Path,default=P/'fits')
    parser.add_argument('--scale',type=float,default=1.)
    cfg=parser.parse_args()
    for label in cfg.runs:run(label,cfg.steps,cfg.engine,cfg.root,cfg.scale)
