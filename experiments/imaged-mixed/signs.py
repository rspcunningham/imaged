"""Post hoc test of the information in the signs of the supplied light coordinates."""
from evaluate import *
@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    nets=load()
    with np.load(DIR/'results/direction-128.npz') as test:
        raw,k,t=test['intensity'],test['kxy'],test['amplitude']
    # Verify that the distinguishing coordinate at 45 degrees is a sign.
    delta=k[:,0]-k[:,1]
    changed=np.linalg.norm(delta,axis=-1)>0
    rot=k.astype('d')@np.array([[1,1],[-1,1]])/np.sqrt(2)
    assert (abs(rot[:,0])==abs(rot[:,1])).all()
    assert ((rot[:,0]!=rot[:,1]).sum(2)[changed]==1).all()
    print('At 45 degrees, all',int(changed.sum()),'changed slots differ only in the sign of one coordinate.')
    # Keep x/y magnitudes exactly and randomly permute quadrants. Within each orbit
    # (±x,±y), the set of coordinates, radii and frames are preserved.
    rng=np.random.default_rng(177843)
    shuffled=k.copy()
    for i in range(len(k)):
        u=abs(k[i,0])
        ix=np.arange(97)
        for p in np.unique(u,axis=0):
            sel=np.flatnonzero((u==p).all(1))
            assert len(sel) in [1,4]
            ix[sel]=rng.permutation(sel)
        # Apply the same permutation in coordinate space to both assignments.
        lookup={tuple(coord):k[i,0,ix[u]] for u,coord in enumerate(k[i,0])}
        for j in range(2):
            shuffled[i,j]=np.stack([lookup[tuple(c)] for c in k[i,j]])
            assert set(map(tuple,k[i,j]))==set(map(tuple,shuffled[i,j]))
    assert np.array_equal(abs(shuffled),abs(k))
    rows=[]
    for i in range(0,len(k),4):
        x=(torch.from_numpy(np.repeat(raw[i:i+4],2,axis=0))+.01).sqrt()
        for key,net in nets.items():
            if key[-1]!='4':continue
            for label,v in [('quadrants',shuffled),('xy_swap',k[:,:,:,::-1])]:
                coords=torch.from_numpy(v[i:i+4].copy().reshape(8,97,2))
                out=orig.inner(net,x,coords).clamp(0,1).numpy()
                for j in range(4):
                    rows.append(dict(seed=i+100000+j,model=key,probe=label,**score_twin(out[2*j:2*j+2],t[i+j])))
    store_csv('signs',rows)
    for key in ('point4','alt4'):
        for p in ('quadrants','xy_swap'):
            z=[r for r in rows if r['model']==key and r['probe']==p]
            def m(k):return np.mean([r[k] for r in z])
            print(key,p,'gain',m('projection')/m('blind_mse'),'skill',1-m('delta_mse')/m('blind_mse'),'choice',m('correct'))
if __name__=='__main__':run()
