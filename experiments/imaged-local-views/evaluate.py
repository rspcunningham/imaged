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
    for key in ['attention']+KEYS:
        net=Continuous(key)
        f=D/('prior' if key=='attention' else tag)/(key+'.pt');dig[key]=sha(f)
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
    for key in ['attention']+KEYS:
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
        samples={'truth_present':a[cy-32:cy+32,cx-32:cx+32],'truth_removed':t[cy-32:cy+32,cx-32:cx+32]}
        for key in models:
            val=predict(models,key,after[:,dy:dy+26,dx:dx+26].contiguous(),k)
            before=float(((orig[key][mid]/.55)**2).mean())
            removed=float(((val[mid[sl]]/.55)**2).mean())
            samples[key+'_present']=orig[key][cy-32:cy+32,cx-32:cx+32]
            x0,y0=cx-4*dx,cy-4*dy
            samples[key+'_removed']=val[y0-32:y0+32,x0-32:x0+32]
            rows.append(dict(seed=seed,axis=ax,model=key,before=before,removed=removed,delta=removed-before))
        if seed in (592300,923900):np.savez_compressed(D/'out'/f'drop_{seed}_{ax}.npz',**samples)
    return rows
import concurrent.futures as cf
from collections import defaultdict
def jscore(a):
    """High precision edge score. Bar scores are calculated from the same float arrays in analyze.py."""
    z=a.astype('d')**2
    white=z[1336:1400,432:612].mean()
    edges=[z[h:h+14,l:r].mean(1).max() for l,r,h in [(500,560,913),(621,685,1281),(259,306,1276)]]
    return float(white),float(100*(np.mean(edges)/white-1))
def display(dst,stem,ys):
    july=stem=='july'
    # Floating arrays are scored before quantization. Store the main panels with 16-bit amplitude.
    limit=65535 if stem in ['july','aligned_592300','spiral_923900','nominal'] else 255
    dtype='uint16' if limit>255 else 'uint8'
    inputs={}
    for key,a in ys.items():
        if july:
            white,edge=jscore(a)
            a=a[72:1372,224:1184]
        else:white=.55**2
        inputs[key]=np.rint(np.clip(a*(limit/(2*np.sqrt(white))),0,limit)).astype(dtype)
    np.savez_compressed(dst/(stem+'.npz'),**inputs)
def probe_coords(k,seed,kind):
    # Same subsets and permutations as the preceding experiment.
    g=np.random.default_rng(seed+4711)
    sub=np.r_[0,g.permutation(np.arange(1,97))]
    ix=np.arange(len(k))
    if kind=='spiral':
        ix=np.r_[0,np.random.default_rng(seed+934).permutation(np.arange(1,97))]
    else:
        for r in (1,2,4,5,6):
            group=np.where(R==r)[0];ix[group]=g.permutation(group)
    radius=k.norm(dim=1,keepdim=True)
    scrambled=k[ix]*(radius/k[ix].norm(dim=1,keepdim=True).clamp_min(1e-6))
    rot=torch.stack([-k[:,1],k[:,0]],1)
    assert torch.allclose(scrambled.norm(dim=1),radius.flatten(),atol=1e-6)
    return sub,scrambled,rot
def test_models(tag='fit'):
    models,dig=load(tag)
    frozen=json.loads((D/'prior/frozen.json').read_text())
    assert all(dig[key]==frozen[key] for key in ('cnn','pixel','attention'))
    return models,dig
@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    dest=D/'out';dest.mkdir(exist_ok=True)
    models,dig=test_models()
    print('frozen',dig,flush=True)
    np.savez(dest/'kernels.npz',**{key:models[key].encoder.weight.detach().cpu().numpy()[:,0] for key in KEYS},
             **{key+'_bias':models[key].encoder.bias.detach().cpu().numpy() for key in KEYS})
    (dest/'frozen.json').write_text(json.dumps(dig,indent=2))
    a,p=chart()
    cases=[('nominal',0),('july',0)]+[(kind,592300+i+j*12) for j,kind in enumerate(['aligned','rotate']) for i in range(12)]+[('spiral',923900+i) for i in range(8)]
    tab=np.load(D/'prior/test_setups.npy')
    rows=defaultdict(list)
    start=time.time()
    @torch.inference_mode()
    def per_case(item):
        i,(kind,seed)=item
        tallies=defaultdict(list)
        label=kind+('_'+str(seed) if seed else '')
        if kind=='july':
            y=torch.from_numpy(np.load(P/'imaged-july-whole/observations.npy'))
            k=K0
        else:
            k,c,ab=setup(seed,kind)
            if kind=='rotate':k=k[aligned(k)]
            elif kind=='spiral':k=torch.from_numpy(np.load(D/'prior/spirals.npy')[i-26])
            if seed:np.testing.assert_array_equal(params(k,c,ab),tab[i-2])
            y=simulate(a,p,k,c,ab)
        if i in (0,1,2,14,26):
            tallies['invariance']+=check_invariance(models,y,k,kind)
        predictions={}
        for name in models:
            pred=predict(models,name,y,k)
            predictions[name]=pred
            base={'case':kind,'seed':seed,'model':name}
            if kind=='july':
                white,rim=jscore(pred)
                # Keep the original fine-bar field at both registrations for scoring.
                np.save(dest/('bars_'+name+'.npy'),pred[932:1004,600:720])
                tallies['july_raw'].append(dict(model=name,white=white,rim=rim))
            else:
                tallies['charts'].append(dict(**base,**score(pred)))
            if not seed and name in ('cnn','pixel'):
                old=np.load(W/name/('july.npy' if kind=='july' else 'syn.npy'))
                np.testing.assert_allclose(pred,old,atol=3.e-5,rtol=2.e-5)
        display(dest,label,predictions)
        if seed:
            tallies['deletion']+=deletion(models,a,p,k,c,ab,predictions,seed)
            sub,wrong,rot=probe_coords(k,seed,kind)
            for name in ['attention']+KEYS:
                base={'case':kind,'seed':seed,'model':name}
                def chips(z):
                    return np.column_stack([z[cy-32:cy+32,cx-32:cx+32] for _,_,_,cx,cy in midpoints()])
                samples={}
                if seed in (592300,923900) and name=='local':
                    samples={'truth':chips(a),'correct':chips(predictions[name]),'point':chips(predictions['point'])}
                probes=[('wrong_angle',y,wrong),('rotate90',y,rot),('nominal',y,K0)]
                if name!='attention':probes.extend([('49',y[sub[:49]],k[sub[:49]]),('73',y[sub[:73]],k[sub[:73]])])
                if name=='local':probes.append(('constant_patch',y,k))
                for test,data,coord in probes:
                    val=models[name].predict(data[None],coord[None],kill_neighbors=test=='constant_patch')[0].numpy()
                    tallies['probes'].append(dict(**base,probe=test,**score(val)))
                    if samples:samples[test]=chips(val)
                if samples:np.savez_compressed(dest/f'probes_{seed}.npz',**samples)
        print(label,round(time.time()-start,2),flush=True)
        return tallies
    threads=int(os.getenv('EVAL_THREADS','4'))
    with cf.ThreadPoolExecutor(threads) as pool:
        for part in pool.map(per_case,enumerate(cases)):
            for name,bucket in part.items():rows[name].extend(bucket)
    for name,bucket in rows.items():csvwrite(dest/(name+'.csv'),bucket)
    hashes={r['sha256'] for r in csv.DictReader((W/'manifest.csv').open())}
    @torch.inference_mode()
    def other(i):
        a,p=generate(40000+i)
        assert hashlib.sha256(a.tobytes()+p.tobytes()).hexdigest() not in hashes
        k,c,ab=setup(730000+i,'rotate')
        k=k[aligned(k)]
        y=simulate(a,p,k,c,ab)
        results=[]; tests=[]
        _,wrong,rot=probe_coords(k,730000+i,'rotate')
        for name in models:
            v=predict(models,name,y,k)
            err=(a-v)**2
            results.append(dict(id=40000+i,family=FAMILIES[i%8],seed=730000+i,model=name,whole=np.sqrt(err.mean()),interior=np.sqrt(err[24:-24,24:-24].mean())))
            if name in ['attention']+KEYS:
                for probe,coord in [('wrong_angle',wrong),('rotate90',rot),('reverse',-k)]:
                    after=predict(models,name,y,coord)
                    def rms(x):return float(np.sqrt(np.mean(x[24:-24,24:-24]**2)))
                    tests.append(dict(id=40000+i,model=name,probe=probe,
                        correct=rms(a-v),changed=rms(a-after),penalty=rms(a-after)-rms(a-v),
                        prediction_change=rms(v-after)))
        return results,tests
    with cf.ThreadPoolExecutor(threads) as pool:
        results,tests=zip(*pool.map(other,range(32)))
        for filename,rows in [('other',results),('other_direction',tests)]:
            csvwrite(dest/(filename+'.csv'),[r for part in rows for r in part])
    assert dig==test_models()[1]
    print('done',round(time.time()-start,2),flush=True)
if __name__=='__main__':run()
