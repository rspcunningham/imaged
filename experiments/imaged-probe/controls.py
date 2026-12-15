"""Held-out sign controls and readout replay. Only one observation is passed at once."""
from extract import *
from probes import Readout,stats
import csv,gzip
@torch.no_grad()
def controls(out):
    net=getnet()
    with np.load(out/'train_transform.npz') as tr:
        m,s,w=[torch.from_numpy(tr['pool_'+str(j)]) for j in range(3)]
    read=Readout().eval().to(memory_format=torch.channels_last)
    read.load_state_dict(torch.load(out/'white.pt',map_location='cpu',weights_only=True))
    ref={}
    with gzip.open(out/'white_101.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            if int(r['disk'])==0 and float(r['angle'])==45:ref[int(r['id'])]=float(r['projection'])
    vals={}
    errors=[]; collapse_err=[]
    generator=torch.Generator().manual_seed(5619)
    for start in range(510000,510256,4):
        xx,kk,tt,hh=map(np.stack,zip(*(sample(i,45,24) for i in range(start,start+4))))
        x=torch.from_numpy(xx).add(.01).sqrt().repeat_interleave(2,dim=0)
        k=torch.from_numpy(kk).flatten(0,1)
        y=torch.from_numpy(tt).double()
        h=torch.from_numpy(hh).double()
        ix=torch.randperm(97,generator=generator)
        net.geo[0].drop='none'
        zz=[]
        def pre(layer,args):zz.append(args[0])
        hook=net.spatial.register_forward_pre_hook(pre)
        def predict(x,k,constant=False):
            inner(net,x,k)
            z=(zz.pop()-m)/s@w
            b=(x[torch.arange(len(k)),k.norm(dim=2).argmin(1),0,0]**2-.04).clamp_min(0).sqrt()
            if constant:b=torch.full_like(b,.52)
            return read(torch.cat((z,torch.zeros_like(z)),-1),b).clamp(0,1)
        for arm in ['intact','constant_skip','order','collapse','zero_product','reverse_product']:
            if arm=='intact':
                p=predict(x,k)
                single=predict(x[:1],k[:1])
                assert (single[0]-p[0]).abs().max()<1e-4
                ref_out=p
            if arm=='constant_skip':p=predict(x,k,True)
            if arm=='order':
                p=predict(x[:,ix],k[:,ix])
                errors.append(float((p-ref_out).abs().max()))
            if arm=='collapse':
                same=k[::2].repeat_interleave(2,dim=0)
                p=predict(x,same)
                collapse_err.append(float((p[::2]-p[1::2]).abs().max()))
            if arm in ('zero_product','reverse_product'):
                net.geo[0].drop='cross' if arm=='zero_product' else 'invert'
                p=predict(x,k)
            r=stats(p.double().view_as(y),y,h)
            if arm=='intact':
                assert max(abs(x.item()-ref[start+i]) for i,x in enumerate(r['projection']))<1e-6
            vals.setdefault(arm,[]).append({key:float(v.sum()) for key,v in r.items()})
        hook.remove()
    print(out,'maximum permutation error',max(errors),'identical-pair discrepancy',max(collapse_err))
    assert max(errors)<.001 and max(collapse_err)<.0001
    with open(out/'controls.csv','w') as f:
        writer=csv.writer(f)
        writer.writerow(['mode','n','choice','recovery','skill','rmse','max_permutation_error'])
        for key,group in vals.items():
            v={k:sum(g[k] for g in group) for k in group[0]}
            row=[key,256,v['correct']/256,v['projection']/v['energy'],1-v['error']/v['energy'],(v['mse']/256)**.5,max(errors)]
            writer.writerow(row)
            print(key,np.round(row[2:6],5))
if __name__=='__main__':
    for folder in sys.argv[1:] or ['results','results/continuous']:
        controls(Path(folder))
    check()
