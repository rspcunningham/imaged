"""Chart, stripe-deletion, ordinary-scene and rotated assignment tests."""
from base import *
RES=OUT
ARMS=NEW
table=write
import charts as ch, challenge as prior, torch
from generate_six import backgrounds
from pairs import camera,truth,setup_pair,H
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from fit_quad import verify
from quadratic import load_arm
from threading import Lock
ANGLE=(0,22.5,45,90)

def load():
    return {a:load_arm(a) for a in NEW}

def turn(s,angle):
    a=np.deg2rad(angle)
    rot=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
    if angle%90==0:rot=np.rint(rot).astype('int64')
    m=s.copy()
    for name in ('refs','high','k'):m[name]=s[name]@rot
    for j in range(2):
        for w in [1,-1]:
            def seen(v):return np.linalg.norm(v['k'][j][:,None]+w*np.vstack([v['refs'],v['high'][j]]),axis=-1)<=s['cutoff']
            assert np.array_equal(seen(s),seen(m))
    x=camera(m,0)
    assert np.array_equal(x,camera(m,1))
    t=np.stack([truth(m,j)[24:-24,24:-24] for j in (0,1)])
    k=m['k'].astype('f')/H
    np.testing.assert_allclose(np.linalg.norm(k[0],axis=-1),np.linalg.norm(k[1],axis=-1),atol=1e-7)
    return x,k,t

@torch.inference_mode()
def pairs(nets):
    samples=[setup_pair(100000+i) for i in range(128)]
    with np.load(DIR/'results/direction-128.npz') as d:
        xx,kk,tt=d['intensity'],d['kxy'],d['amplitude']
    def part(ang):
        data=[turn(s,ang) for s in samples]
        x,k,t=map(np.stack,zip(*data))
        if ang==0:
            for a,b in [(x,xx),(k,kk),(t,tt)]:assert np.array_equal(a,b)
        return x,k,t
    @torch.inference_mode()
    def block(inputs):
        ang,i,Xs,Ks,Ts=inputs
        x=(torch.from_numpy(np.repeat(Xs,2,axis=0))+.01).sqrt()
        k=torch.from_numpy(Ks.reshape(-1,97,2))
        rows=[];panels={}
        if i==0:panels[f'G_{ang}']=Ts[0]
        for a,net in nets.items():
            pred=prior.inner(net,x,k).clamp(0,1).numpy()
            if i==0:
                panels[f'{a}_{ang}']=pred[:2]
                solo=prior.inner(net,x[:1],k[:1]).clamp(0,1).numpy()
                np.testing.assert_allclose(pred[:1],solo,atol=2e-5,rtol=1e-5)
            for j in range(len(Ts)):
                arr=prior.compare(pred[2*j:2*j+2],Ts[j])
                rows.append(dict(angle=ang,model=a,seed=100000+i+j,**arr))
        return rows,panels
    stats=[];ims={};begin=time.monotonic()
    with ThreadPoolExecutor(int(os.environ.get('EVAL_THREADS',4))) as pool:
        for angle in ANGLE:
            x,k,t=part(angle)
            for rows,saved in pool.map(block,[(angle,i,x[i:i+3],k[i:i+3],t[i:i+3]) for i in range(0,128,3)]):
                stats.extend(rows);ims.update(saved)
            print('pairs',angle,round(time.monotonic()-begin,1),flush=True)
    table('pairs',stats)
    np.savez_compressed(RES/'pairs.npz',**ims)

def optics(kind,seed):
    if kind in ('angles','disk'):
        k,c,ab=ch.camera_setup('aligned',seed)
        pos=layouts(k.numpy(),seed)
        idx=1 if kind=='angles' else 2
        bg=backgrounds(k.numpy(),pos)[idx]
        return torch.from_numpy(pos[idx]),c,ab,torch.from_numpy(bg)
    else:
        return (*ch.camera_setup(kind,seed),ch.offset)

def recon(net,x,k):
    return ch.predict(net,x,k)

def feature_error(q,ref):
    return float(np.sqrt(np.mean((((q.astype('d')/.55)**2)-((ref.astype('d')/.55)**2))**2)))

def chart(nets):
    start=time.monotonic()
    with np.load(ch.P/'imaged-synthetic/truth.npz') as sample:
        a,p=sample['amplitude'],sample['phase']
    np.testing.assert_array_equal(a,np.load(ch.P/'imaged-inverse-demo/target.npy'))
    view=list(ch.fine_rois())
    cases=[('aligned' if i<12 else 'rotate',592300+i) for i in range(24)]+[('spiral',923900+i) for i in range(8)]
    cases+=[(kind,592300+i) for kind in ('angles','disk') for i in range(12)]
    cases+=[('nominal',0),('july',0)]
    # Use the first holdout of each kind for inspection. Never select on measured error.
    originals=np.load(ch.PRE/'prior/test_setups.npy')
    jobs=list(enumerate(cases))
    examples={'aligned':592300,'rotate':592312,'spiral':923900,'angles':592300,'disk':592300,'nominal':0,'july':0}
    @torch.inference_mode()
    def one(job):
        idx,(kind,seed)=job
        real=kind=='july'
        show=examples[kind]==seed
        save={};dec={};rows=defaultdict(list)
        if real:
            y=torch.from_numpy(np.load(ch.P/'imaged-july-whole/observations.npy'));k=ch.K0
        else:
            k,c,ab,bg=optics(kind,seed)
            if idx<32:np.testing.assert_array_equal(ch.params(k,c,ab),originals[idx])
            y=ch.simulate(a,p,k,c,ab,bg)
        pred={}
        assert y.shape[0]==97 and k.shape==(97,2)
        for label,net in nets.items():
            z=recon(net,y,k);pred[label]=z
            record=dict(model=label,case=kind,seed=seed)
            if real:
                white,rim=ch.jscore(z)
                rows['real'].append(dict(**record,white=white,rim=rim))
            else:
                rows['charts'].append(dict(**record,**ch.score(z)))
            if show:
                if real:
                    save[label]=z[72:1372,224:1184].astype('float16')
                    save['bar_'+label]=z[932:1004,600:720].copy()
                else:save[label]=z.astype('float16')
                chip=y[:,:32,:42].contiguous()
                ix=np.random.default_rng(378).permutation(97)
                anchor=recon(net,chip,k)
                perm=recon(net,chip[ix],k[ix])
                rolled=recon(net,chip.roll((1,2),(1,2)),k)
                pe=float(np.max(np.abs(perm-anchor)))
                se=float(np.max(np.abs(np.roll(rolled,(-4,-8),(0,1))-anchor)))
                assert max(pe,se)<1e-4
                rows['checks'].append(dict(**record,permutation=pe,shift=se))
        if seed:
            probe_kind='spiral' if kind in ('spiral','disk') else kind
            _,mix,_=ch.wrong(k,seed,probe_kind)
            for axis,erase,mid,chip,obj,detail in view:
                erased=a.copy()
                assert erased[erase].max()<1.e-4
                erased[erase]=.55
                after=ch.simulate(erased,p,k,c,ab,bg)[(slice(None),)+chip].contiguous()
                before=y[(slice(None),)+chip].contiguous()
                target=a[obj][detail]
                true_after=erased[obj][detail]
                true_delta=(true_after.astype('d')/.55)**2-(target.astype('d')/.55)**2
                if show:dec[axis+'G']=np.stack([target,true_after])
                for label,net in nets.items():
                    full=pred[label]
                    old=full[obj]
                    new=recon(net,after,k)
                    pre=float(np.mean((full[mid]/.55)**2))
                    post=float(np.mean((new[mid[obj]]/.55)**2))
                    r0=old[detail];r1=new[detail]
                    if show:dec[axis+label]=np.stack([r0,r1])
                    pred_delta=(r1.astype('d')/.55)**2-(r0.astype('d')/.55)**2
                    shuffled=recon(net,before,mix)[detail]
                    if show:np.testing.assert_allclose(recon(net,before,k)[detail],r0,atol=1.e-5,rtol=0)
                    rows['stripes'].append(dict(model=label,case=kind,seed=seed,axis=axis,before=pre,removed=post,
                        delta=post-pre,correct=feature_error(r0,target),shuffled=feature_error(shuffled,target),
                        response_rmse=np.mean((pred_delta-true_delta)**2)**.5))
        if show and kind in ('aligned','disk','july'):
            # Use the identical display conversion for prior and new models.
            for tag in nets:
                amp=save[tag].astype('f')
                if real:
                    save['zoom_'+tag]=amp[860:932,376:496].astype('f2')
                    amp=amp.reshape(650,2,480,2).mean((1,3))
                save[tag]=np.rint(amp*255).astype('uint8')
            np.savez_compressed(RES/(kind+'.npz'),**save)
            if seed:np.savez_compressed(RES/('delete_'+kind+'.npz'),**dec)
        print('chart',kind,seed,round(time.monotonic()-start,1),flush=True)
        return rows
    @torch.inference_mode()
    def scene(i):
        a,p=ch.generate(40000+i)
        k,c,ab,bg=optics('rotate',730000+i)
        y=ch.simulate(a,p,k,c,ab,bg)
        out=[]
        for label,net in nets.items():
            diff=recon(net,y,k)-a
            out.append(dict(model=label,seed=730000+i,family=ch.FAMILIES[i%8],
                            interior=np.sqrt((diff[24:-24,24:-24]**2).mean()),whole=np.sqrt((diff**2).mean())))
        return out
    with ThreadPoolExecutor(int(os.environ.get('EVAL_THREADS',4))) as pool:
        results=defaultdict(list)
        for rows in pool.map(one,jobs):
            for key,items in rows.items():results[key].extend(items)
        for key,items in results.items():table(key,items)
        print('all charts done',round(time.monotonic()-start,2),flush=True)
        table('other',[row for group in pool.map(scene,range(32)) for row in group])
    print('all scenes done',round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    verify()
    nets=load()
    if '--only-chart' not in sys.argv:pairs(nets)
    if '--only-pairs' not in sys.argv:chart(nets)
    verify()
