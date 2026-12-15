"""Hold all weights fixed. Replay the prior twin and chart benchmarks."""
from common import *
import torch
import challenge as orig
import charts as ch
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

def load():
    state=json.loads((RES/'manifest.json').read_text())
    nets={}
    for key in ARMS:
        p=RES/(key+'.pt')
        assert sha(p)==state['weights'][key]
        net=orig.Continuous(key[:-1])
        net.load_state_dict(torch.load(p,map_location='cpu',weights_only=True))
        nets[key]=net.requires_grad_(False).eval()
    return nets

def score_twin(hat,target):
    arr=orig.compare(hat,target)
    mid=(hat.mean(0,dtype='d')-target.mean(0,dtype='d'))
    arr['shared_mse']=np.mean(mid**2)
    assert abs(arr['shared_mse']+arr['delta_mse']-arr['mse'])<1e-10
    assert abs(arr['wrong_mse']-arr['mse']-4*arr['projection'])<1e-10
    return arr

@torch.inference_mode()
def twin_eval(nets):
    data=np.load(DIR/'results/direction-128.npz')
    views=data['intensity'];coords=data['kxy'];t=data['amplitude'];seeds=data['seed']
    assert np.array_equal(seeds,np.arange(100000,100128))
    assert np.array_equal((coords[:,0]**2).sum(-1),(coords[:,1]**2).sum(-1))
    pred={key:[] for key in nets};rows=[];routes=[]
    for i in range(len(seeds)):
        x=(torch.from_numpy(views[i])[None].expand(2,-1,-1,-1)+.01).sqrt()
        k=torch.from_numpy(coords[i])
        assert torch.equal(x[0],x[1])
        for key,net in nets.items():
            hat=orig.inner(net,x,k).clamp(0,1).numpy()
            if i in (0,63,127):
                # Ensure the network never needs to see the matching twin in its batch.
                for j in range(2):
                    solo=orig.inner(net,x[j:j+1],k[j:j+1]).clamp(0,1)[0].numpy()
                    np.testing.assert_allclose(hat[j],solo,atol=2e-5,rtol=1e-5)
            pred[key].append(hat)
            rows.append(dict(seed=seeds[i],model=key,**score_twin(hat,t[i])))
            if key.startswith('alt'):
                # Swap direction assignments only where the two early light blocks use them.
                # Both rows have identical frames, radii, and centre-light indices.
                def swap(block,args):
                    return args[0],args[1].flip(0)
                handles=[block.register_forward_pre_hook(swap) for block in net.rounds]
                try: crossed=orig.inner(net,x,k).clamp(0,1).numpy().astype('d')
                finally:
                    for handle in handles:handle.remove()
                actual=hat[0].astype('d')-hat[1]
                mixed=crossed[0]-crossed[1]
                true=t[i,0].astype('d')-t[i,1]
                routes.append(dict(model=key,seed=seeds[i],power=np.mean(true**2),
                    early=np.mean((actual-mixed)*.5*true),late=np.mean((actual+mixed)*.5*true),
                    early_swapped=np.mean((crossed-t[i])**2),late_swapped=np.mean((crossed[::-1]-t[i])**2)))
    store_csv('pairs',rows)
    store_csv('routes',routes)
    np.savez_compressed(RES/'pair_images.npz',target=t,**{k:np.stack(v) for k,v in pred.items()})
    print('paired tests complete',flush=True)

@torch.inference_mode()
def charts(nets):
    torch.set_num_threads(1)
    table=np.load(ch.PRE/'prior/test_setups.npy')
    truth=np.load(ch.P/'imaged-synthetic/truth.npz')
    a,p=truth['amplitude'],truth['phase']
    cases=[('nominal',0),('july',0)]+[('aligned' if i<12 else 'rotate',592300+i) for i in range(24)]+[('spiral',923900+i) for i in range(8)]
    rois=list(ch.fine_rois())
    start=time.time()
    @torch.inference_mode()
    def one(args):
        i,(kind,seed)=args
        reference=i in (0,1,2,14,26)
        rr=defaultdict(list)
        tag=kind+('_'+str(seed) if seed else '')
        if kind=='july':
            y=torch.from_numpy(np.load(ch.P/'imaged-july-whole/observations.npy'));k=ch.K0
        else:
            k,c,ab=ch.camera_setup(kind,seed)
            if seed:np.testing.assert_array_equal(ch.params(k,c,ab),table[i-2])
            y=ch.simulate(a,p,k,c,ab)
        pred={}
        for key,net in nets.items():
            z=ch.predict(net,y,k)
            pred[key]=z
            if kind=='july':
                w,h=ch.jscore(z)
                rr['real'].append(dict(model=key,white=w,rim=h))
            else:rr['charts'].append(dict(model=key,case=kind,seed=seed,**ch.score(z)))
            if reference:
                v=y[:,:39,:46].contiguous()
                ref=ch.predict(net,v,k)
                ix=np.random.default_rng(1111).permutation(97)
                perm=ch.predict(net,v[ix],k[ix])
                shifted=ch.predict(net,v.roll((1,2),(1,2)),k)
                pe=float(np.max(abs(perm-ref))); se=float(np.max(abs(np.roll(shifted,(-4,-8),(0,1))-ref)))
                assert max(pe,se)<1.e-4
                rr['invariance'].append(dict(model=key,case=kind,permutation_max=pe,shift_max=se))
        if reference:
            np.savez_compressed(RES/(tag+'.npz'),**pred)
        if seed:
            sub,mix,rot=ch.wrong(k,seed,kind)
            # Only the two fine triplets are scored in the angle interventions.
            # Check that local predictions equal the full-field reads before perturbation.
            for ax,erase,mid,chip,obj,detail in rois:
                ta=a.copy(); assert ta[erase].max()<1.e-4
                ta[erase]=.55
                new=ch.simulate(ta,p,k,c,ab)[(slice(None),)+chip].contiguous()
                orig_chip=y[(slice(None),)+chip].contiguous()
                target=(a[obj][detail].astype('d')/.55)**2
                for key,net in nets.items():
                    full=pred[key]
                    before=float(((full[mid]/.55)**2).mean())
                    after=ch.predict(net,new,k)
                    removed=float(((after[mid[obj]]/.55)**2).mean())
                    rr['deletions'].append(dict(model=key,seed=seed,axis=ax,before=before,removed=removed,delta=removed-before))
                    for test,kk in [('correct',k),('shuffle',mix),('rotate90',rot)]:
                        val=ch.predict(net,orig_chip,kk)[detail]
                        if test=='correct':assert np.max(np.abs(val-full[obj][detail]))<1.e-5
                        err=np.sqrt(np.mean(((val.astype('d')/.55)**2-target)**2))
                        rr['angle'].append(dict(model=key,seed=seed,axis=ax,probe=test,rmse=err))
        print(tag,round(time.time()-start,2),flush=True)
        return rr

    @torch.inference_mode()
    def other(i):
        a,p=ch.generate(40000+i)
        k,c,ab=ch.camera_setup('rotate',730000+i)
        y=ch.simulate(a,p,k,c,ab)
        out=[]
        for key,net in nets.items():
            diff=ch.predict(net,y,k)-a
            out.append(dict(model=key,seed=730000+i,family=ch.FAMILIES[i%8],
                            interior=np.sqrt((diff[24:-24,24:-24]**2).mean()),whole=np.sqrt((diff**2).mean())))
        return out
    d=defaultdict(list)
    with ThreadPoolExecutor(int(os.environ.get('EVAL_THREADS',4))) as pool:
        for res in pool.map(one,enumerate(cases)):
            for key,part in res.items():d[key].extend(part)
        for key,part in d.items():store_csv(key,part)
        print('charts complete',flush=True)
        store_csv('other',[r for part in pool.map(other,range(32)) for r in part])
    print('all evaluations complete',round(time.time()-start,2),flush=True)
if __name__=='__main__':
    torch.set_num_threads(4)
    nets=load()
    twin_eval(nets)
    charts(nets)
    load()
