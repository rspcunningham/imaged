"""Frozen twin test and independent copies for a supervised diagnostic."""
from sets import *
from pairs import pair,H,O
import csv,hashlib,time
from pathlib import Path
PRE=D/'reference' if (D/'reference').exists() else P/'imaged-local-views'
def weights(name):
    if name=='alt':return O/'fit/alt.pt'
    return PRE/('prior' if name=='attention' else 'fit')/(name+'.pt')
def model(name):
    f=weights(name)
    if name!='alt':
        assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads((PRE/'out/frozen.json').read_text())[name]
    net=Continuous(name)
    net.load_state_dict(torch.load(f,map_location='cpu',weights_only=True))
    return net
def write(file,items):
    with (O/file).open('w') as f:
        out=csv.DictWriter(f,fieldnames=items[0].keys())
        out.writeheader();out.writerows(items)
def inner(net,x,k):
    if net.kind=='attention':x=x[:,:,2:-2,2:-2]
    elif net.kind!='alt':x=x[:,:,1:-1,1:-1]
    return net(x,k)
def batch(ids,size=18):
    frames=[];coords=[];objects=[]
    for i in ids:
        y,k,t,s=pair(i,size)
        frames.extend((y,y));coords.extend(k);objects.extend(t[:,24:-24,24:-24])
    return (torch.from_numpy(np.stack(frames))+.01).sqrt(),torch.from_numpy(np.stack(coords)),torch.from_numpy(np.stack(objects))
def tune(names):
    # Separate supervised diagnostic. No held-out charts or evaluation pairs are seen here.
    n=2048
    configs={}
    for name in names:
        net=model(name).train()
        opt=torch.optim.AdamW(net.parameters(),lr=.00085,weight_decay=.0001,foreach=True)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=n,eta_min=.00008)
        configs[name]=(net,opt,sched)
    log=[]; bucket=[];t=time.time()
    for step in range(1,n+1):
        x,k,y=batch([2*step-2,2*step-1])
        errs=[]
        for name,(net,opt,sched) in configs.items():
            opt.zero_grad(set_to_none=True)
            out=inner(net,x,k)
            loss=(out-y).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),.15)
            opt.step();sched.step()
            errs.append(loss.item())
        bucket.append(errs)
        if step%128==0 or step in (1,16,48):
            rmse=np.sqrt(np.mean(bucket,axis=0))
            assert np.isfinite(rmse).all()
            row=dict(step=step,seconds=round(time.time()-t,2),**dict(zip(names,rmse)))
            print(row,flush=True)
            log.append(row);bucket=[]
    for name,(net,_,_) in configs.items():torch.save(net.state_dict(),O/(name+'_tuned.pt'))
    write('tune_'+'_'.join(names)+'.csv',log)
def calibrated(s,raw,k):
    # Positive control given the support candidates, flat pupil radius and camera background.
    # Regress local beat sinusoids (including detector integration) to recover complex coefficients.
    n=raw.shape[-1]
    x=2*np.pi*(np.arange(n)+.375)/H
    coords=np.rint(k*H).astype(int)
    def visible(u):return np.linalg.norm(coords+u,axis=1)<=s['cutoff']
    def cos_wave(q):return np.exp(1j*(q[0]*x[None,:]+q[1]*x[:,None]))
    def beat(signal,freq):
        phase=cos_wave(freq).reshape(-1)
        design=np.stack([np.ones(n*n),phase.real,-phase.imag],1)
        _,real,imag=np.linalg.lstsq(design,signal.ravel(),rcond=None)[0]
        return (real+1j*imag)/(2*np.prod(np.sinc(freq/H)/np.sinc(freq/(4*H))))
    centre=np.linalg.norm(coords,axis=1).argmin()
    field=np.sqrt(raw[centre].mean()-s['bg'][centre])
    wave=np.arange(4*n)*2*np.pi/(4*H)
    def component(q,coeff):
        return 2*(coeff*np.exp(1j*(q[0]*wave[None,:]+q[1]*wave[:,None]))).real
    pred=field
    for r,q in zip(s['refs'],s['high']):
        c=beat(raw[visible(0)&visible(r)].mean(0),r)/field
        d=beat(raw[visible(r)&visible(q)].mean(0),q-r)/c.conjugate()
        pred=pred+component(r,c)+component(q,d)
    return pred[24:-24,24:-24]
def compare(out,target):
    out=out.astype('d');target=target.astype('d')
    delta=(target[0]-target[1])*.5
    rec=(out[0]-out[1])*.5
    energy=np.mean(delta**2)
    def mse(x):return float(np.mean(x*x))
    # An exactly label-blind model must score 0 on skill and 50% on the balanced two-option task.
    direct=((out-target)**2).mean((1,2))
    crossed=((out-target[::-1])**2).mean((1,2))
    return dict(mse=mse(out-target),wrong_mse=mse(out-target[::-1]),blind_mse=energy,
                delta_mse=mse(rec-delta),change=mse(rec),projection=float(np.mean(rec*delta)),
                correct=.5+.5*np.sign(crossed-direct).mean(),pair_match=.5+.5*np.sign(np.mean(rec*delta)))
@torch.inference_mode()
def test(names,tuned=False):
    models={name:model(name).eval() for name in names}
    if tuned:
        for name,net in models.items():net.load_state_dict(torch.load(O/(name+'_tuned.pt'),map_location='cpu',weights_only=True))
    suffix='trained' if tuned else 'frozen'
    rows=[]; examples={}; meta=[]; routes=[]
    for j in range(128):
        v,coord,t,s=pair(100000+j,24)
        target=t[:,24:-24,24:-24]
        pred={}
        if not tuned:
            pred['blind']=np.repeat(target.mean(0,keepdims=True),2,axis=0)
            pred['calibrated']=np.stack([calibrated(s,v,k) for k in coord])
            assert abs(pred['calibrated']-target).max()<1.e-5
            meta.append(dict(seed=s['seed'],cutoff=s['cutoff'],changed=s['hot'].sum(),
                        f1x=s['high'][0,0],f1y=s['high'][0,1],f2x=s['high'][1,0],f2y=s['high'][1,1]))
        k=torch.from_numpy(coord)
        x=(torch.from_numpy(v)[None].expand(2,-1,-1,-1)+.01).sqrt()
        for name,net in models.items():
            pred[name]=inner(net,x,k).clamp(0,1).numpy()
            if name=='alt':
                # Flip direction inputs to light attention while retaining the true coordinates
                # in the final light pooling path. The two rows have bit-identical input images.
                def flip_metadata(block,args):
                    return args[0],args[1].flip(0)
                hooks=[block.register_forward_pre_hook(flip_metadata) for block in net.rounds]
                try:
                    cross=inner(net,x,k).clamp(0,1).numpy().astype('d')
                finally:
                    for hook in hooks:hook.remove()
                actual=pred[name].astype('d')
                dt=target[0].astype('d')-target[1]
                obs=actual[0]-actual[1]; flipped=cross[0]-cross[1]
                early=(obs-flipped)*.5
                late=(obs+flipped)*.5
                assert np.allclose(early+late,obs)
                routes.append(dict(seed=s['seed'],energy=np.mean(dt**2),total=np.mean(dt*obs),
                        prior_rounds=np.mean(dt*early),final_pool=np.mean(dt*late),
                        swapped_early_mse=np.mean((cross-target)**2),swapped_late_mse=np.mean((cross[::-1]-target)**2)))
        for name,p in pred.items():rows.append(dict(seed=s['seed'],model=name,**compare(p,target)))
        if j==0:
            i=int(np.argmax(v.reshape(97,-1).std(1)*s['hot']))
            examples=dict(target=target,k=coord,views=v,hot=s['hot'],idx=i,cutoff=s['cutoff']/H,**pred)
    write(suffix+'.csv',rows)
    if routes:write('route_'+suffix+'.csv',routes)
    if not tuned:write('test_pairs.csv',meta)
    np.savez_compressed(O/(suffix+'.npz'),**examples)
    summarize(rows)
def summarize(rows):
    for name in dict.fromkeys(row['model'] for row in rows):
        scores=[r for r in rows if r['model']==name]
        def avg(k):return np.mean([r[k] for r in scores])
        print(name,'rmse %.6f swapped %.6f skill %.4f gain %.4f accuracy %.4f pair %.4f'%(
        avg('mse')**.5,avg('wrong_mse')**.5,1-avg('delta_mse')/avg('blind_mse'),
        avg('projection')/avg('blind_mse'),avg('correct'),avg('pair_match')),flush=True)
if __name__=='__main__':
    torch.set_num_threads(4)
    if sys.argv[1]=='tune':tune(sys.argv[2:])
    elif sys.argv[1]=='check':
        torch.set_num_threads(1)
        rows=[]
        for j in range(128):
            v,k,t,s=pair(100000+j)
            pred=np.stack([calibrated(s,v,c) for c in k])
            assert np.abs(pred-t[:,24:-24,24:-24]).max()<1.e-5
            rows.append(dict(model='calibrated',**compare(pred,t[:,24:-24,24:-24])))
        summarize(rows)
    else:test(sys.argv[2:],sys.argv[1]=='trained')
