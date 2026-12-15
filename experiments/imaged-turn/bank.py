"""Generate matched crops, new ordinary scenes on disk layouts, and both orientations of each pair."""
from base import *
import multiprocessing as mp
from generate_six import mem,backgrounds
from optics import generate,simulate,setup,W,PRE,params,torch
from pairs import setup_pair,camera,truth,H
def scene(j):
    i=j+1024
    a,p=generate(i)
    assert hashlib.sha256(a.tobytes()+p.tobytes()).hexdigest()==ref[i]
    a,p,filled=enrich(a,p,i)
    k,c,ab=setup(182000+i)
    assert np.array_equal(params(k,c,ab),settings[i])
    kk=layouts(k.numpy(),i)
    bg=torch.from_numpy(backgrounds(k.numpy(),kk)[2])
    k=torch.from_numpy(kk[2])
    s=(simulate(a,p,k,c,ab,bg)+.01).sqrt()
    z=(bg+.01).sqrt()
    im=((s-z).half().float()+z).numpy()
    for r,(y,x) in enumerate(loc[j]):
        images[j,r]=im[:,y:y+18,x:x+18]
        targets[j,r]=a[4*y+24:4*y+48,4*x+24:4*x+48]
    coords[j]=k
    return dict(id=i,base=ref[i],sample=hashlib.sha256(a.tobytes()+p.tobytes()).hexdigest(),k=hashlib.sha256(k.numpy().tobytes()).hexdigest())
def build_pair(i):
    orig=setup_pair(i)
    a=angles[i]
    rot=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
    for mode in [0,1]:
        s=orig.copy()
        if mode:
            for key in ['refs','high','k']:s[key]=s[key]@rot
        v=camera(s,0,18)
        assert np.array_equal(v,camera(s,1,18)) and v.min()>0
        px[mode,i]=np.sqrt(v+.01)
        pk[mode,i]=s['k'].astype('f')/H
        pt[mode,i]=np.stack([truth(s,j,18)[24:-24,24:-24] for j in (0,1)])
        assert np.max(abs(np.linalg.norm(pk[mode,i,0],axis=-1)-np.linalg.norm(pk[mode,i,1],axis=-1)))<1.e-7
        assert np.max(abs(pt[mode,i,0]-pt[mode,i,1]))>.01
    return dict(id=i,angle_deg=np.degrees(a),radius=orig['cutoff'],changes=int(orig['hot'].sum()))
if __name__=='__main__':
    torch.set_num_threads(1)
    ctx=mp.get_context('fork')
    n=1024
    g=np.random.default_rng(882014)
    orders=np.stack([g.permutation(n) for _ in range(16)]).reshape(2,STEPS,4)
    loc=g.integers(127,size=(n,16,2))
    angles=np.random.default_rng(882015).uniform(-np.pi,np.pi,size=2*STEPS)
    settings=np.load(PRE/'prior/setups.npy')
    ref=[s.split(',')[2] for s in (W/'manifest.csv').read_text().splitlines()[1:]]
    images=mem((n,16,97,18,18),'f');coords=mem((n,97,2),'f');targets=mem((n,16,24,24),'f')
    px=mem((2,2*STEPS,97,18,18),'f'); pk=mem((2,2*STEPS,2,97,2),'f');pt=mem((2,2*STEPS,2,24,24),'f')
    begin=time.time()
    print('begin',time.ctime())
    with ctx.Pool(4) as pool:
        for name,f,total in [('scenes',scene,n),('train_pairs',build_pair,2*STEPS)]:
            rows=[]
            for row in pool.imap(f,range(total),chunksize=2):
                rows.append(row)
                if len(rows)%128==0:print(name,len(rows),round(time.time()-begin,2))
            write(name,rows)
    print('ready',time.ctime())
    def run():
        import fit_turn as fit
        fit.train(images,coords,targets,orders,px,pk,pt)
    while not (HERE/'done').exists():
        if (HERE/'go').exists():
            (HERE/'go').rename(HERE/'active')
            sub=ctx.Process(target=run);sub.start();sub.join()
            print('exit',sub.exitcode,time.ctime())
            if sub.exitcode==0:break
        time.sleep(1)
