"""Compare paired measurements at the SAME query. No learned predictions."""
from common import *
from pairs import setup_pair,H,camera,truth
def match(k):
    # Assign B's frames to A's order so that the requested light is the same.
    slots={tuple(v):i for i,v in enumerate(k[1])}
    ix=np.array([slots[tuple(v)] for v in k[0]])
    assert np.array_equal(k[0],k[1,ix])
    return ix
def audit():
    bench=np.load(DIR/'results/direction-128.npz')
    out=[]
    for j,seed in enumerate(bench['seed']):
        s=setup_pair(seed)
        x=bench['intensity'][j]
        assert np.array_equal(x,camera(s,0)) and np.array_equal(x,camera(s,1))
        k=s['k'];ix=match(k)
        delta=(x.astype('d')-x[ix])
        dc=delta.mean((1,2));ac=delta.std((1,2))
        visible=np.any(delta!=0,(1,2))
        assert visible.sum()>1 and not visible[np.linalg.norm(k[0],axis=-1).argmin()]
        p=int(ac.argmax())
        assert ix[p]!=p
        q=ix[p]
        out.append(dict(seed=seed,identical=int((~visible).sum()),different=int(visible.sum()),different_pattern=int((ac>1e-8).sum()),
                        mean_power=(delta**2).mean(),max_std=ac[p],matched_slot=p,second_slot=q,
                        kx=k[0,p,0]/H,ky=k[0,p,1]/H,remaining_support=int(visible.sum()-2)))
    store_csv('queries',out)
    for name in ['identical','different','different_pattern','remaining_support']:
        z=np.array([r[name] for r in out])
        print(name,z.min(),z.mean(),z.max(),z.sum(),z.mean()/97)
if __name__=='__main__':audit()
