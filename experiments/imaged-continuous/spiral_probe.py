"""Exploratory after observing the layout crossover. No parameters change."""
from evaluate import *
import concurrent.futures as cf
@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    models,dig=load('fit')
    assert dig==json.loads((D/'out/frozen.json').read_text())
    archive=np.load(D/'out/test_setups.npy')[-8:]
    a,p=chart()
    main=list(csv.DictReader((D/'out/charts.csv').open()))
    @torch.inference_mode()
    def one(i):
        row=archive[i]
        c,ab,k=row[0],row[1:4],torch.tensor(row[4:].reshape(-1,2),dtype=torch.float32)
        y=simulate(a,p,k,c,ab)
        seed=923900+i
        actual={name:predict(models,name,y,k) for name in models}
        for name,x in actual.items():
            e=next(r['finest_intensity_rmse'] for r in main if int(r['seed'])==seed and r['model']==name)
            assert abs(score(x)['finest_intensity_rmse']-float(e))<1e-5
        dels=deletion(models,a,p,k,c,ab,actual,seed)
        def unit(a):return a/a.norm(dim=1,keepdim=True).clamp_min(1e-7)
        shuf=np.r_[0,np.random.default_rng(seed+934).permutation(np.arange(1,97))]
        cases={'true':k,'nominal':K0,'nominal_radius':unit(k)*K0.norm(dim=1,keepdim=True),
            'nominal_direction':unit(K0)*k.norm(dim=1,keepdim=True),'shuffled_direction':unit(k[shuf])*k.norm(dim=1,keepdim=True)}
        tab=[]
        for test,coord in cases.items():
            for name in KEYS:
                x=actual[name] if test=='true' else predict(models,name,y,coord)
                tab.append(dict(seed=seed,model=name,probe=test,**score(x)))
        for test,embed,standardize in [('nominal_radius_scale_only',k,cases['nominal_radius']),('nominal_radius_embed_only',cases['nominal_radius'],k)]:
            for name in KEYS:
                x=models[name].predict(y[None],embed[None],standardize[None])[0].numpy()
                tab.append(dict(seed=seed,model=name,probe=test,**score(x)))
        return tab,dels
    with cf.ThreadPoolExecutor(4) as pool:all_rows=list(pool.map(one,range(8)))
    csvwrite(D/'out/spiral_probes.csv',[r for tab,_ in all_rows for r in tab])
    csvwrite(D/'out/spiral_deletion.csv',[r for _,tab in all_rows for r in tab])
    assert load('fit')[1]==dig
if __name__=='__main__':run()
