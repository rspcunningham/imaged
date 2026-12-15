from design import *
from optics import generate,simulate,setup,W,PRE,params,torch,offset,R,mask,fw,FPMForwardModel
import mmap,multiprocessing as mp
def mem(shape,dtype):
    return np.ndarray(shape,dtype=dtype,buffer=mmap.mmap(-1,int(np.prod(shape))*np.dtype(dtype).itemsize))
def backgrounds(k,kk):
    radii=np.linalg.norm(k,axis=1)
    # Closest original radius gives each disk view the same offset rule as the ring data.
    dist=np.linalg.norm(kk,axis=2)
    idx=np.argmin(np.abs(dist[:,:,None]-radii[None,None,:]),axis=-1)
    bg=offset.numpy()[idx]
    for b in bg[:2]:assert np.array_equal(b,offset.numpy())
    return bg
def make_cameras(k,indices):
    # Deapodization and detector integration are constant for all camera setups.
    # Precompute the shared parameter-free tensors and vary the illumination only.
    return [FPMForwardModel(fw.window,torch.from_numpy(k[j,:,0])/4,torch.from_numpy(k[j,:,1])/4) for j in indices]
def sample(i):
    a,p=generate(i)
    assert hashlib.sha256(a.tobytes()+p.tobytes()).hexdigest()==ref[i]
    k,c,ab=setup(182000+i)
    assert np.array_equal(params(k,c,ab),settings[i])
    kk=layouts(k.numpy(),i)
    bg=backgrounds(k.numpy(),kk)
    K[i]=kk
    Z[i]=np.sqrt(bg+.01)[:,:,:,0].reshape(3,97)
    pupil=mask(c,ab)[None,None]
    cams=make_cameras(kk,range(3))
    pos=loc[i]
    y=pos[:,0,None,None]+np.arange(SIDE)[None,:,None]
    x=pos[:,1,None,None]+np.arange(SIDE)[None,None,:]
    yy=pos[:,0,None,None]*4+20+np.arange(32)[None,:,None]
    xx=pos[:,1,None,None]*4+20+np.arange(32)[None,None,:]
    af,pf,fill=enrich(a,p,i)
    mask_crop=fill[yy,xx]
    for t,amp in enumerate([a,af]):
        obj=torch.from_numpy(amp)*torch.exp(1j*torch.from_numpy(p))
        T[t,i]=amp[yy,xx]
        for j,cam in enumerate(cams):
            out=cam.capture_intensity(cam.windowed_spectra(obj[None],slice(None))*pupil)[0]+torch.from_numpy(bg[j])
            assert torch.isfinite(out).all()
            if i==0 and t==0 and j==0:torch.testing.assert_close(out,simulate(a,p,k,c,ab),atol=1.e-6,rtol=1.e-6)
            norm=(out+.01).sqrt()-torch.from_numpy(Z[i,j,:,None,None])
            X[3*t+j,i]=norm.numpy().transpose(1,2,0)[y,x].transpose(0,3,1,2)
    return dict(scene=i,base=ref[i],fine=hashlib.sha256(af.tobytes()+p.tobytes()).hexdigest(),coords=hashlib.sha256(kk.tobytes()).hexdigest(),stamped=float(mask_crop.mean()),changed=float(np.mean(T[1,i]!=T[0,i])),crops=int(mask_crop.any((1,2)).sum()))
if __name__=='__main__':
    torch.set_num_threads(1)
    n=N if '--test' not in sys.argv else 4
    order,loc=schedule()
    settings=np.load(PRE/'prior/setups.npy')
    ref=[s.split(',')[2] for s in (W/'manifest.csv').read_text().splitlines()[1:]]
    K=mem((n,3,97,2),np.float32)
    Z=mem((n,3,97),np.float32)
    X=mem((6,n,REPS,97,SIDE,SIDE),np.float16)
    T=mem((2,n,REPS,32,32),np.float32)
    start=time.monotonic();rows=[]
    print('start',time.ctime(),X.nbytes,flush=True)
    ctx=mp.get_context('fork')
    with ctx.Pool(4) as pool:
        for i,row in enumerate(pool.imap(sample,range(n))):
            rows.append(row)
            if i<3 or (i+1)%32==0:print(i+1,round(time.monotonic()-start,2),flush=True)
    if n!=N:
        print('checks',rows[0],np.std(X[0].astype('f')),np.std(T[0]));sys.exit()
    table('scenes',rows)
    print('ready',time.ctime(),flush=True)
    def call(name):
        import importlib
        importlib.import_module(name).go(X,T,K,Z,order)
    while not (ROOT/'done').exists():
        if (ROOT/'go').exists():
            name=(ROOT/'go').read_text().strip()
            (ROOT/'go').rename(ROOT/'active')
            print('running',name,time.ctime(),flush=True)
            child=ctx.Process(target=call,args=(name,)); child.start();child.join()
            print('finished',name,child.exitcode,time.ctime(),flush=True)
            (ROOT/'active').rename(ROOT/'last')
        time.sleep(1)
