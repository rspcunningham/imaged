"""Size of the pair difference at successive stages. This is not a decoding probe."""
from evaluate import *
@torch.inference_mode()
def stages():
    torch.set_num_threads(1)
    cases=[setup_pair(100000+i) for i in range(128)]
    data={a:[turn(s,a) for s in cases] for a in (0,45)}
    rows=[]
    for key in 'TQVAD':
        net=load_arm(key)
        saved={}
        def hook(tag):
            def get(module,args,out):saved[tag]=out
            return get
        def before(module,args):saved['pooled']=args[0]
        net.geo.register_forward_hook(hook('coordinates'))
        net.spatial.register_forward_pre_hook(before)
        net.spatial[0].register_forward_hook(hook('block1'))
        net.spatial[1].register_forward_hook(hook('block2'))
        for ang in (0,45):
            for i in range(0,128,4):
                x,k,t=map(np.stack,zip(*data[ang][i:i+4]))
                inp=(torch.from_numpy(np.repeat(x,2,axis=0))+.01).sqrt()
                coords=torch.from_numpy(k.reshape(-1,97,2))
                saved['output']=prior.inner(net,inp,coords).clamp(0,1)
                changes={}
                for name,v in saved.items():
                    u=v[0::2]-v[1::2]
                    if name=='coordinates':
                        hot=(coords[::2]!=coords[1::2]).any(-1)
                        changes[name]=u.square().sum((-1,-2))/(hot.sum(-1)*u.shape[-1])
                    else:
                        # Compare the same central spatial cells at every layer.
                        if name=='pooled':u=u[:,4:-4,4:-4]
                        elif name=='block1':u=u[:,2:-2,2:-2]
                        changes[name]=u.reshape(4,-1).square().mean(1)
                for j in range(4):rows.append(dict(model=key,angle=ang,seed=i+j+100000,**{tag:float(x[j]) for tag,x in changes.items()}))
        print('inspected',key,flush=True)
    write('stage_mse',rows)
    stats=[]
    for key in 'TQVAD':
        def rms(a,name):return np.mean([v[name] for v in rows if v['angle']==a and v['model']==key])**.5
        for tag in changes:
            lo=rms(0,tag);hi=rms(45,tag)
            stats.append(dict(model=key,stage=tag,rms0=lo,rms45=hi,ratio=hi/lo))
    write('stage_summary',stats)
if __name__=='__main__':stages()
