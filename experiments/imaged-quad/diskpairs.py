"""A second pair family with 96 disk draws, a centre light and exact matched frames."""
from base import *
from pairs import setup_pair,camera,truth,H
def draw(seed,angle,n):
    s=setup_pair(seed)
    a=s['refs'];b=s['high'];c=s['cutoff']
    flip=int(np.sign(b[0,1]-a[0,1]))
    g=np.random.default_rng(1781613+seed)
    for attempt in range(1000):
        r=2.2*c*np.sqrt(g.random(96))
        phi=g.uniform(-np.pi,np.pi,96)
        k=np.vstack(([0.,0.],r[:,None]*np.column_stack([np.cos(phi),np.sin(phi)])))
        def vis(v):return np.linalg.norm(k+v,axis=-1)<=c
        def reaches(v):return vis(v)|vis(-v)
        hot=reaches(b[0])|reaches(b[1])
        if any((vis(x)&vis(0)).sum()<1 or (vis(x)&vis(y)).sum()<2 for x,y in zip(a,b)):continue
        if np.any(hot&vis(0)) or np.any(reaches(a[0])&reaches(a[1])):continue
        if np.any(reaches(b[0])&reaches(a[1])) or np.any(reaches(b[1])&reaches(a[0])):continue
        if np.any(reaches(b[0])&reaches(b[1])):continue
        k2=k.copy()
        k2[hot]=flip*k[hot,::-1]
        def supported(q):
            def v(x):return np.linalg.norm(q+x,axis=-1)<=c
            return all((v(x)&v(0)).sum()>=1 and (v(x)&v(y)).sum()>=2 for x,y in zip(a,b))
        if not supported(k2):continue
        break
    else:raise RuntimeError(seed)
    ix=g.permutation(97)
    rot=np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])
    s['k']=np.stack([k,k2])[:,ix]@rot
    s['hot']=hot[ix]
    s['bg']=np.array([.03,.004,.002,.0013])[np.digitize(np.linalg.norm(k[ix],axis=1)/c,[1.1,1.575,1.895])]
    s['refs']=a@rot;s['high']=b@rot
    x=camera(s,0,n)
    assert np.array_equal(x,camera(s,1,n))
    coords=s['k'].astype('f')/H
    assert np.max(abs(np.linalg.norm(coords[0],axis=-1)-np.linalg.norm(coords[1],axis=-1)))<1.e-7
    t=np.stack([truth(s,j,n)[24:-24,24:-24] for j in range(2)])
    assert np.max(abs(t[0]-t[1]))>.01
    return x,coords,t,(hot.sum(),attempt)
if __name__=='__main__':
    a=np.random.default_rng(882015).uniform(-np.pi,np.pi,size=4096)
    print(np.asarray([draw(i,a[i],18)[3] for i in range(300)]).mean(0))
