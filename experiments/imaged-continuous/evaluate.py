"""Evaluation only. All five predictors run frozen on the same simulator outputs."""
from sets import *
from fit_sets import KEYS
from reconstruct import load_model
from score_chart import score
from diversity import FAMILIES
import hashlib,time,csv
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def csvwrite(f,rows):
    with open(f,'w') as out:
        w=csv.DictWriter(out,list(rows[0]));w.writeheader();w.writerows(rows)
def aligned(k):
    # Map each ring to the nearest cyclic alignment of its angular slots using metadata alone.
    idx=np.arange(97)
    for r in [1,2,4,5,6]:
        ids=np.where(R==r)[0]
        choices=[np.roll(ids,i) for i in range(len(ids))]
        idx[ids]=min(choices,key=lambda x:float((k[x]-K0[ids]).square().sum()))
    assert len(np.unique(idx))==97
    return idx
def load(tag):
    models={'cnn':load_model(),'pixel':network.load('pixel')}
    dig={}
    for key,fn in [('cnn',P/'imaged-inverse-demo/large_long_10000.pt'),('pixel',W/'pixel/weights.pt')]:
        dig[key]=sha(fn)
        assert dig[key]==json.loads((W/key/'frozen.json').read_text())['sha256']
    for key in KEYS:
        net=Continuous(key)
        f=D/tag/(key+'.pt');dig[key]=sha(f)
        net.load_state_dict(torch.load(f,map_location='cpu',weights_only=True))
        models[key]=net
    for net in models.values():net.eval().requires_grad_(False)
    return models,dig
def predict(models,key,y,k):
    b=y[None].clamp_min(0)
    if key=='cnn':a=models[key](b)
    elif key=='pixel':a=models[key].predict(b)
    else:a=models[key].predict(b,k[None])
    assert torch.isfinite(a).all()
    return a[0].numpy()
def chart():
    src=np.load(P/'imaged-synthetic/truth.npz')
    return src['amplitude'],src['phase']
def check_invariance(models,y,k,case):
    rows=[]
    for key in KEYS:
        v=y[:,:56,:62].contiguous()
        ref=predict(models,key,v,k)
        idx=np.random.default_rng(123).permutation(len(v))
        after=predict(models,key,v[idx],k[idx])
        shift=predict(models,key,torch.roll(v,(1,2),(1,2)),k)
        pe=float(abs(after-ref).max())
        se=float(abs(np.roll(shift,(-4,-8),(0,1))-ref).max())
        assert max(pe,se)<.0001,(key,pe,se)
        rows.append(dict(case=case,model=key,permutation_max=pe,shift_max=se))
    return rows
def midpoints():
    for b in json.loads((P/'imaged-inverse-demo/chart.json').read_text())['bars']:
        if (b['group'],b['element'])!=(9,3):continue
        ax=b['axis'];u,v=np.meshgrid(np.arange(576)-b['cx'],np.arange(576)-b['cy'])
        if ax=='Y':u,v=v,u
        pitch=b['pitch']
        yield ax,(abs(u)<pitch/4)&(abs(v)<1.25*pitch),(abs(u)<=pitch/8)&(abs(v)<=.6*pitch),b['cx'],b['cy']
def deletion(models,a,p,k,c,ab,orig,seed):
    rows=[]
    for ax,erase,mid,cx,cy in midpoints():
        t=a.copy()
        assert t[erase].max()<1.e-4
        t[erase]=.55
        after=simulate(t,p,k,c,ab)
        # Full width valid inference on a small chip covering the controlled change.
        dx,dy=cx//4-13,cy//4-13
        sl=np.s_[dy*4:dy*4+104,dx*4:dx*4+104]
        for key in models:
            val=predict(models,key,after[:,dy:dy+26,dx:dx+26].contiguous(),k)
            before=float(((orig[key][mid]/.55)**2).mean())
            removed=float(((val[mid[sl]]/.55)**2).mean())
            rows.append(dict(seed=seed,axis=ax,model=key,before=before,removed=removed,delta=removed-before))
    return rows
@torch.inference_mode()
def run(tag='fit',folder='out',short=False):
    torch.set_num_threads(1)
    dest=D/folder;dest.mkdir(exist_ok=True)
    models,dig=load(tag)
    (dest/'frozen.json').write_text(json.dumps(dig,indent=2))
    print('frozen',dig,flush=True)
    ratios,counts,integrity,dels=[],[],[],[]
    a,p=chart()
    assert np.array_equal(a,np.load(P/'imaged-inverse-demo/target.npy'))
    t=time.time()
    cases=[('nominal',0),('july',0)]+[(kind,592300+i+j*12) for j,kind in enumerate(['aligned','rotate']) for i in range(12)]
    cases += [('spiral',923900+i) for i in range(8)]
    import concurrent.futures as cf
    workers=int(os.getenv('EVAL_THREADS','4'))
    hold=[]
    @torch.inference_mode()
    def run_case(item):
        i,(kind,seed)=item
        ratios,counts,integrity,dels,hold=[],[],[],[],[]
        if kind=='july':
            y=torch.from_numpy(np.load(P/'imaged-july-whole/observations.npy'))
            k=K0
        else:
            k,c,ab=setup(seed,kind)
            if kind=='rotate':k=k[aligned(k)]
            if kind=='spiral':
                k=torch.from_numpy(np.load(D/'spirals.npy')[seed-923900])
                # As in every arm, the pedestal depends on the nominal slot.
                # Remove the coupling between actual lighting direction and slot index
                # from the new encoders by supplying only the continuous coordinates.
                assert torch.equal(k[0],K0[0])
            if seed:hold.append(params(k,c,ab))
            y=simulate(a,p,k,c,ab)
        label=kind+('_'+str(seed) if seed else '')
        print(label,round(time.time()-t,2),flush=True)
        orig={}
        display=i in (0,1,2,14,26)
        if display:
            np.save(dest/(label+'_raw.npy'),y[0].numpy())
            integrity+=check_invariance(models,y,k,kind)
        for key in models:
            val=predict(models,key,y,k)
            orig[key]=val
            if display:np.save(dest/(label+'_'+key+'.npy'),val)
            if key not in KEYS and kind in ('nominal','july'):
                prev=np.load(W/key/('syn.npy' if not seed and kind=='nominal' else 'july.npy'))
                np.testing.assert_allclose(prev,val,atol=3.e-5,rtol=2.e-5)
            if kind!='july':
                ratios.append(dict(case=kind,seed=seed,model=key,**score(val)))
        if not seed or short:return ratios,counts,integrity,dels,hold
        if not short:
            # Normalized amplitude divided by reference white, sampled
            # to a byte over [0, 2]. Display only. All scores use float predictions.
            np.savez_compressed(dest/(label+'_display.npz'),**{k:np.clip(np.rint(v*(255/1.1)),0,255).astype('u1') for k,v in orig.items()})
        if kind=='spiral':return ratios,counts,integrity,dels,hold
        dels+=deletion(models,a,p,k,c,ab,orig,seed)
        # Remove captures with a nested selection, or preserve every reading and break directional labels.
        g=np.random.default_rng(seed+4711)
        subset=np.r_[0,g.permutation(np.arange(1,97))]
        shuffle=np.arange(97)
        for r in [1,2,4,5,6]:
            ix=np.where(R==r)[0];shuffle[ix]=g.permutation(ix)
        bad=k[shuffle];bad=bad*(k.norm(dim=-1,keepdim=True)/bad.norm(dim=-1,keepdim=True).clamp_min(1.e-6))
        for probe,data,coord in [('49',y[subset[:49]],k[subset[:49]]),('73',y[subset[:73]],k[subset[:73]]),('wrong_angle',y,bad),('nominal_k',y,K0)]:
            for key in KEYS:
                val=predict(models,key,data,coord)
                counts.append(dict(case=kind,seed=seed,model=key,probe=probe,**score(val)))
        return ratios,counts,integrity,dels,hold
    with cf.ThreadPoolExecutor(workers) as pool:
        for bucket in pool.map(run_case,enumerate(cases[:3] if short else cases)):
            for tab,part in zip((ratios,counts,integrity,dels,hold),bucket):tab.extend(part)
    csvwrite(dest/'charts.csv',ratios)
    csvwrite(dest/'invariance.csv',integrity)
    if not short:
        csvwrite(dest/'deletion.csv',dels)
        csvwrite(dest/'probes.csv',counts)
        np.save(dest/'test_setups.npy',hold)
        scenes=[]
        hashes={r['sha256'] for r in csv.DictReader((W/'manifest.csv').open())}
        @torch.inference_mode()
        def run_obj(i):
            scenes=[]
            a,p=generate(40000+i);assert hashlib.sha256(a.tobytes()+p.tobytes()).hexdigest() not in hashes
            k,c,ab=setup(730000+i,'rotate')
            k=k[aligned(k)]
            y=simulate(a,p,k,c,ab)
            for key in models:
                e=(a-predict(models,key,y,k))**2
                scenes.append(dict(id=40000+i,family=FAMILIES[i%8],seed=730000+i,model=key,whole=np.sqrt(e.mean()),interior=np.sqrt(e[24:-24,24:-24].mean())))
            if i%4==3:print('textures',i+1,round(time.time()-t,1),flush=True)
            return scenes
        with cf.ThreadPoolExecutor(workers) as pool:
            for part in pool.map(run_obj,range(32)):scenes.extend(part)
        csvwrite(dest/'other.csv',scenes)
    assert dig==load(tag)[1]
    print('evaluated',round(time.time()-t,1),flush=True)
if __name__=='__main__':
    if len(sys.argv)>1:run(sys.argv[1],sys.argv[2],True)
    else:run()
