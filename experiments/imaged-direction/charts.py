"""Frozen evaluation on equivalent measurements. No direction pairs enter these fits."""
from challenge import *
from score_chart import score
from reconstruct import load_model
from diversity import FAMILIES
import concurrent.futures as cf
from collections import defaultdict
from copy import deepcopy
from types import MethodType

def camera_setup(kind,seed):
    k,c,ab=setup(seed,kind)
    if kind=='rotate':
        idx=np.arange(97)
        for r in (1,2,4,5,6):
            ids=np.nonzero(R==r)[0]
            idx[ids]=min((np.roll(ids,i) for i in range(len(ids))),key=lambda ix:float((k[ix]-K0[ids]).square().sum()))
        k=k[idx]
    elif kind=='spiral':k=torch.from_numpy(np.load(PRE/'prior/spirals.npy')[seed-923900])
    return k,c,ab

def wrong(k,seed,kind):
    g=np.random.default_rng(seed+4711)
    sub=np.r_[0,g.permutation(np.arange(1,97))]
    ix=np.arange(len(k))
    if kind=='spiral':
        ix=np.r_[0,np.random.default_rng(seed+934).permutation(np.arange(1,97))]
    else:
        for r in (1,2,4,5,6):
            group=np.where(R==r)[0];ix[group]=g.permutation(group)
    r=k.norm(dim=-1,keepdim=True)
    mix=k[ix]*r/k[ix].norm(dim=1,keepdim=True).clamp_min(1e-6)
    assert torch.allclose(mix.norm(dim=1),r.flatten(),atol=1e-6)
    return sub,mix,torch.stack([-k[:,1],k[:,0]],1)

def jscore(z):
    z=z.astype('d')**2
    white=z[1336:1400,432:612].mean()
    edges=[z[h:h+14,l:r].mean(1).max() for l,r,h in [(500,560,913),(621,685,1281),(259,306,1276)]]
    return float(white),float(100*(np.mean(edges)/white-1))

def previous():
    return {'cnn':load_model().eval(),'pixel':network.load('pixel').eval(),
        'point':model('point').eval(),'local':model('local').eval()}

def predict(net,y,k):
    z=net.predict(y[None],k[None])[0].numpy()
    assert np.isfinite(z).all()
    return z

def pictures(label,y,k,z):
    # The previous models are frozen. Regenerate only the displayed panels on a clean replay.
    old=PRE/'out'/(label+'.npz')
    def quant(a):
        if label=='july':
            w,_=jscore(a)
            a=a[72:1372,224:1184]
        else:w=.55**2
        return np.rint(np.clip(a*(65535/(2*np.sqrt(w))),0,65535)).astype('uint16')
    vals={'alt':quant(z)}
    if not old.exists():
        for name,net in previous().items():
            if name=='cnn':pred=net(y[None].clamp_min(0))[0].numpy()
            elif name=='pixel':pred=net.predict(y[None].clamp_min(0))[0].numpy()
            else:pred=predict(net,y,k)
            vals[name]=quant(pred)
    np.savez_compressed(O/(label+'.npz'),**vals)

def self_only(block,x,f):
    return block.gated_v(x)[...,:4]
def ignore_geo(block,x,f):
    return AlternatingBlock.angular(block,x,torch.zeros_like(f))

def fine_rois():
    for b in json.loads((P/'imaged-inverse-demo/chart.json').read_text())['bars']:
        if (b['group'],b['element'])!=(9,3):continue
        cx,cy,ax=b['cx'],b['cy'],b['axis']
        u,v=np.meshgrid(np.arange(576)-cx,np.arange(576)-cy)
        if ax=='Y':u,v=v,u
        pitch=b['pitch'];rad=int(np.ceil(1.35*pitch))
        erase=(abs(u)<pitch/4)&(abs(v)<1.25*pitch)
        mid=(abs(u)<=pitch/8)&(abs(v)<=.6*pitch)
        i,j=cy//4-13,cx//4-13
        chip=np.s_[i:i+26,j:j+26]
        obj=np.s_[4*i:4*i+104,4*j:4*j+104]
        detail=np.s_[cy-4*i-rad:cy-4*i+rad+1,cx-4*j-rad:cx-4*j+rad+1]
        yield ax,erase,mid,chip,obj,detail

@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    start=time.time()
    assert int((O/'fit/step').read_text())==10000
    assert np.array_equal(np.loadtxt(O/'fit/counts.csv'),np.loadtxt(PRE/'prior/counts.csv'))
    net=model('alt').eval()
    frozen=hashlib.sha256(weights('alt').read_bytes()).hexdigest()
    variants={'self_only':deepcopy(net),'ignore_geo':deepcopy(net)}
    for name,fn in [('self_only',self_only),('ignore_geo',ignore_geo)]:
        for block in variants[name].rounds:block.angular=MethodType(fn,block)
    tab=np.load(PRE/'prior/test_setups.npy')
    truth=np.load(P/'imaged-synthetic/truth.npz')
    a,p=truth['amplitude'],truth['phase']
    cases=[('nominal',0),('july',0)]+[('aligned' if i<12 else 'rotate',592300+i) for i in range(24)]+[('spiral',923900+i) for i in range(8)]
    rois=list(fine_rois())
    @torch.inference_mode()
    def one(args):
        i,(kind,seed)=args
        res=defaultdict(list)
        tag=kind+('_'+str(seed) if seed else '')
        if kind=='july':
            y=torch.from_numpy(np.load(P/'imaged-july-whole/observations.npy'));k=K0
        else:
            k,c,ab=camera_setup(kind,seed)
            if seed:np.testing.assert_array_equal(params(k,c,ab),tab[i-2])
            y=simulate(a,p,k,c,ab)
        pred=predict(net,y,k)
        if i in (0,1,2,14,26):
            pictures(tag,y,k,pred)
            v=y[:,:56,:62].contiguous()
            ref=predict(net,v,k)
            idx=np.random.default_rng(123).permutation(97)
            perm=predict(net,v[idx],k[idx])
            shifted=predict(net,v.roll((1,2),(1,2)),k)
            pe=float(np.max(abs(perm-ref)))
            se=float(np.max(abs(np.roll(shifted,(-4,-8),(0,1))-ref)))
            assert max(pe,se)<1e-4
            res['invariance'].append(dict(case=kind,permutation_max=pe,shift_max=se))
        if kind=='july':
            w,h=jscore(pred)
            np.save(O/'july_bars.npy',pred[932:1004,600:720])
            res['july_raw'].append(dict(model='alt',white=w,rim=h))
        else:
            row=dict(case=kind,seed=seed,model='alt',**score(pred))
            res['charts'].append(row)
        if seed:
            sub,mix,rot=wrong(k,seed,kind)
            def fine(m,x,kk):
                errs=[]
                for ax,_,_,chip,obj,detail in rois:
                    patch=predict(m,x[(slice(None),)+chip].contiguous(),kk)[detail]
                    errs.append(np.sqrt(np.mean(((patch.astype('d')/.55)**2-(a[obj][detail].astype('d')/.55)**2)**2)))
                return np.mean(errs)
            assert abs(fine(net,y,k)-row['finest_intensity_rmse'])<1e-5
            for test,m,x,kk in [('wrong_angle',net,y,mix),('rotate90',net,y,rot),('nominal',net,y,K0),
                       ('49',net,y[sub[:49]],k[sub[:49]]),('73',net,y[sub[:73]],k[sub[:73]])]+[(nm,v,y,k) for nm,v in variants.items()]:
                res['probes'].append(dict(case=kind,seed=seed,model='alt',probe=test,finest_intensity_rmse=fine(m,x,kk)))
            for ax,erase,mid,chip,obj,detail in rois:
                t=a.copy();assert t[erase].max()<1.e-4
                t[erase]=.55
                after=simulate(t,p,k,c,ab)
                val=predict(net,after[(slice(None),)+chip].contiguous(),k)
                before=float(((pred[mid]/.55)**2).mean())
                removed=float(((val[mid[obj]]/.55)**2).mean())
                res['deletion'].append(dict(model='alt',seed=seed,axis=ax,before=before,removed=removed,delta=removed-before))
        print(tag,round(time.time()-start,2),flush=True)
        return res
    @torch.inference_mode()
    def scene(i):
        a,p=generate(40000+i);seed=730000+i
        k,c,ab=camera_setup('rotate',seed)
        y=simulate(a,p,k,c,ab)
        _,mix,rot=wrong(k,seed,'rotate')
        z=predict(net,y,k)
        def rms(u):return float(np.sqrt((u[24:-24,24:-24]**2).mean()))
        row=dict(id=40000+i,family=FAMILIES[i%8],seed=seed,model='alt',whole=np.sqrt(((z-a)**2).mean()),interior=rms(z-a))
        probes=[]
        for label,coord in [('wrong_angle',mix),('rotate90',rot),('reverse',-k)]:
            zz=predict(net,y,coord)
            probes.append(dict(id=40000+i,model='alt',probe=label,correct=rms(z-a),changed=rms(zz-a),penalty=rms(zz-a)-rms(z-a),prediction_change=rms(zz-z)))
        return row,probes
    d=defaultdict(list)
    with cf.ThreadPoolExecutor(int(os.environ.get('EVAL_THREADS',4))) as pool:
        for res in pool.map(one,enumerate(cases)):
            for key,part in res.items():d[key].extend(part)
        for key,part in d.items():write('alt_'+key+'.csv',part)
        result,probes=zip(*pool.map(scene,range(32)))
        write('alt_other.csv',result)
        write('alt_other_direction.csv',[q for part in probes for q in part])
    assert frozen==hashlib.sha256(weights('alt').read_bytes()).hexdigest()
    (O/'alt.sha256').write_text(frozen+'  fit/alt.pt\n')
    print('finished',round(time.time()-start,2))
if __name__=='__main__':run()
