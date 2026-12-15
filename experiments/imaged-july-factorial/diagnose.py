"""Same support pixels for the four-mode and sensitivity replays."""
from metrics import *
from local import support, calibrate
from scipy.optimize import brentq
def fixed_gain(p,y,g):
    # Convex amplitude loss, with a nonnegative offset. Fit on support pixels only.
    w=g*p[support]+.01
    t=amplitude(y[support])
    def f(b):return 1-np.mean(t/np.sqrt(w+b))
    b=brentq(f,0,1+np.max(y[support])) if f(0)<0 else 0.
    return g,b
def diagnostics(f):
    pairs=json.loads(f.read_text())
    dest=f.with_suffix('.csv')
    if "--force" not in sys.argv and dest.exists() and dest.stat().st_mtime>max(Path(__file__).stat().st_mtime,f.stat().st_mtime):return pairs
    k,arm=pairs['fold'],pairs['arm']
    src=D/'inputs'/f'fold{k}'
    fields=f.parent/'1000.npz'
    names=json.loads((src/'names.json').read_text())
    obs=np.load(src/'observed.npy',mmap_mode='r')
    ratio=1./float(obs[0].max())
    if 'S' not in arm and 'G' not in arm:return pairs
    saved=fields.with_suffix('.projection.npy')
    variants=dict(original=np.load(saved)[16:])
    if 'S' in arm:
        for tag in ['point','refined']:variants[tag]=np.load(fields.with_suffix(f'.{tag}.npy'))
    if 'G' in arm:
        gains=np.load(fields)['allg'][97:].astype(float)*ratio
        variants['fixed_gain']=variants['original']
    records=[]
    for j,led in enumerate(names[97:]):
        y=obs[97+j].astype(float)*ratio
        for mode,pred in variants.items():
            p=pred[j].astype(float).clip(min=0.)
            g,b=fixed_gain(p,y,gains[j]) if mode=='fixed_gain' else calibrate(p[support],y[support],True)
            v=amplitude(g*p+b)-amplitude(y)
            row=dict(arm=arm,fold=k,mode=mode,filename=led,ring=int(led[4:6]),gain=g,offset=b)
            for name,sub in [('g9','g9'),('g93','g9e3')]:
                r=[v[box] for key,box in boxes.items() if key.startswith(sub)]
                row[name]=np.mean([np.mean(x*x) for x in r])
                row[name+'_detail']=np.mean([x.var() for x in r])
            records.append(row)
    pd.DataFrame(records).to_csv(dest,index=False)
    return pairs
def collect_diagnostics():
    # Recompute the lightweight pair checks when read from cache.
    pairs=[]
    for f in sorted((D/'fits').glob('fold*/*/1000.optics.json')):
        a=diagnostics(f)
        src=D/'inputs'/f"fold{a['fold']}"
        names=json.loads((src/'names.json').read_text())
        d=np.load(f.parent/'1000.npz')
        g=d['gains'].astype(float)
        ring4=g[np.array([n.startswith('imG-04') for n in names[:97]])]/np.exp(np.log(g[:16]).mean())
        a.update(min_gain4=ring4.min(),max_gain4=ring4.max(),spread4=ring4.max()/ring4.min())
        z=d['object']
        a.update(peak_amplitude=max(abs(z[y:y+14,x:b]).max().item() for x,b,y in EDGES))
        pairs.append(a)
    if not pairs:return
    pd.DataFrame(pairs).to_csv(T/'opposite.csv',index=False)
    paths=sorted((D/'fits').glob('fold*/*/1000.optics.csv'))
    if not paths:return
    all_rows=pd.concat([pd.read_csv(f) for f in paths])
    all_rows.to_csv(T/'frozen_led.csv',index=False)
    z=all_rows[all_rows.ring>=4]
    z.groupby(['arm','mode'])[['g9','g9_detail','g93','g93_detail']].mean().to_csv(T/'frozen.csv')
if __name__=='__main__':
    while True:
        if "--watch" not in sys.argv:
            collect_diagnostics()
        else:
            for f in sorted((D/"fits").glob("fold*/*/1000.optics.json")): diagnostics(f)
        if '--watch' not in sys.argv or len(list((D/'fits').glob('fold*/*/1000.optics.json')))==36:break
        time.sleep(40)
