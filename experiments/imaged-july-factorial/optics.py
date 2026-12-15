"""Post-fit checks on the prior ring 4 pair and the angular quadrature."""
from engine import *
import json,sys,time
torch.set_num_threads(1)
@torch.no_grad()
def audit(f):
    where=f.with_suffix('.optics.json')
    if "--force" not in sys.argv and where.exists() and where.stat().st_mtime>max(f.stat().st_mtime,Path(__file__).stat().st_mtime):return
    arm=f.parent.name
    k=f.parent.parent.name
    names=json.loads((D/'inputs'/k/'names.json').read_text())
    idx=[names.index(f'imG-04-{name}.npy') for name in ['03','15']]
    y=np.load(D/'inputs'/k/'observed.npy',mmap_mode='r')[idx].astype(float)
    assert (max(idx)<M)==(min(idx)<M)
    d=np.load(f)
    z,p,sh=[torch.from_numpy(d[key]) for key in ('object','pupil','shifts')]
    u=render(z,p,sh[idx]).numpy().astype(float)
    a=dict(arm=arm,fold=int(k[-1]),in_sample=int(idx[0]<M))
    for t,w in [('obs',y),('raw',u)]:
        a[t+'_mean_ratio']=w[1].mean()/w[0].mean()
        a[t+'_sd_ratio']=w[1].std()/w[0].std()
    for j,v in enumerate(['03','15']):
        a['corr'+v]=np.corrcoef(y[j].ravel(),u[j].ravel())[0,1]
    if a['in_sample'] or 'G' in arm:
        g=d['gains'][idx] if a['in_sample'] else d['allg'][idx]
        a['gain_ratio']=float(g[1]/g[0])
        a['scaled_sd_ratio']=a['gain_ratio']*a['raw_sd_ratio']
    if sh.shape[1]==4:
        # Refine the angular sampling by interleaving four directions on the same circle.
        # The object, pupil and angles remain frozen. The gain and background are
        # estimated from disjoint pixels for each held-out exposure as in the main test.
        rays=sh[M:]
        center=rays.mean(1,keepdims=True)
        diagonal=center+(rays-center)@torch.tensor([[1.,1.],[-1.,1.]])/(2**.5)
        q0=render(z,p,center,32).numpy()
        q4=np.load(f.with_suffix('.projection.npy'))[16:]
        q8=(q4+render(z,p,diagonal,32).numpy())*.5
        for tag,q in [('point',q0),('refined',q8)]:
            tmp=f.with_suffix(f'.{tag}.npy')
            np.save(tmp,q)
            a[tag+'_rel']=float(np.linalg.norm(q-q4)/np.linalg.norm(q4))
    tmp=where.with_suffix('.temp')
    tmp.write_text(json.dumps(a));tmp.replace(where)
    print(f.parent,flush=True)
if __name__=='__main__':
    while True:
        for f in sorted((D/'fits').glob('fold*/*/1000.npz')):
            if f.with_suffix('.check').exists():audit(f)
        if '--watch' not in sys.argv or len(list((D/'fits').glob('fold*/*/1000.optics.json')))==36:break
        time.sleep(30)
