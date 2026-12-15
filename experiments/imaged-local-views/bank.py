import os,time,hashlib,multiprocessing as mp,mmap,traceback
from optics import *
def allocate(shape,dt=np.float16):
    return np.ndarray(shape,dtype=dt,buffer=mmap.mmap(-1,int(np.prod(shape))*np.dtype(dt).itemsize))
def sample(i):
    a,p=generate(i)
    k,c,ab=setup(182000+i)
    s=(simulate(a,p,k,c,ab)+.01).sqrt()
    assert torch.isfinite(s).all()
    # keep dim signals at high precision
    signals[i]=(s-(offset+.01).sqrt()).half().numpy()
    targets[i]=a
    kk[i]=k
    return i,params(k,c,ab),hashlib.sha256(a.tobytes()+p.tobytes()).hexdigest()
if __name__=='__main__':
    torch.set_num_threads(1)
    n=2048
    signals=allocate((n,97,144,144))
    targets=allocate((n,576,576))
    kk=allocate((n,97,2),np.float32)
    t=time.time()
    print('start',time.ctime(),flush=True)
    ref=[s.split(',')[2] for s in (W/'manifest.csv').read_text().splitlines()[1:]]
    meta=[]
    with mp.get_context('fork').Pool(4) as pool:
        for i,par,sha in pool.imap(sample,range(n),chunksize=2):
            assert sha==ref[i]
            meta.append(par)
            if i<3 or (i+1)%128==0:print(i+1,round(time.time()-t,1),flush=True)
    assert np.array_equal(np.load(D/'prior/setups.npy'),np.array(meta))
    print('ready',time.ctime(),flush=True)
    def work(cmd):
        from fit_sets import train
        train(cmd,torch.from_numpy(signals),torch.from_numpy(targets),torch.from_numpy(kk))
    while not (D/'done').exists():
        if (D/'go').exists():
            cmd=(D/'go').read_text().strip()
            (D/'go').rename(D/'active')
            print('command',cmd,time.ctime(),flush=True)
            child=mp.get_context('fork').Process(target=work,args=(cmd,))
            child.start();child.join()
            print('finished',child.exitcode,time.ctime(),flush=True)
            (D/'active').rename(D/'last')
        time.sleep(1)
