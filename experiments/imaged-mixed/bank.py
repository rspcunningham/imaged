"""Regenerate ordinary examples and cache the exact crops needed by the four arms in shared RAM."""
from common import *
import mmap,multiprocessing as mp
from optics import generate,simulate,setup,W,PRE,params,torch,offset
def allocate(shape,dt=np.float32):
    return np.ndarray(shape,dtype=dt,buffer=mmap.mmap(-1,int(np.prod(shape))*np.dtype(dt).itemsize))
def sample(i):
    a,p=generate(i)
    k,c,ab=setup(182000+i)
    # Match the high precision dark-field storage used by the parent experiment.
    s=(simulate(a,p,k,c,ab)+.01).sqrt()
    z=(offset+.01).sqrt()
    s=((s-z).half().float()+z).numpy()
    for rep in range(4):
        y,x=loc[rep,i]
        ordinary[rep,i]=s[:,y:y+18,x:x+18]
        labels[rep,i]=a[4*y+24:4*y+48,4*x+24:4*x+48]
    coords[i]=k
    return i,params(k,c,ab),hashlib.sha256(a.tobytes()+p.tobytes()).hexdigest()
if __name__=='__main__':
    torch.set_num_threads(1)
    n=2048
    ordinary=allocate((4,n,97,18,18))
    labels=allocate((4,n,24,24))
    coords=allocate((n,97,2))
    order,loc=batches()
    ref=[s.split(',')[2] for s in (W/'manifest.csv').read_text().splitlines()[1:]]
    meta=[]
    t=time.time()
    print('start',time.ctime(),flush=True)
    ctx=mp.get_context('fork')
    with ctx.Pool(4) as pool:
        for i,par,sha0 in pool.imap(sample,range(n),chunksize=2):
            assert sha0==ref[i]
            meta.append(par)
            if i<3 or (i+1)%128==0: print(i+1,round(time.time()-t,1),flush=True)
    assert np.array_equal(np.load(PRE/'prior/setups.npy'),np.array(meta))
    print('ready',time.ctime(),flush=True)
    def work(job):
        from train import experiment
        experiment(ordinary,labels,coords,order,job)
    while not (BASE/'done').exists():
        if (BASE/'go').exists():
            cmd=(BASE/'go').read_text().strip()
            (BASE/'go').rename(BASE/'active')
            print('command',cmd,time.ctime(),flush=True)
            child=ctx.Process(target=work,args=(cmd,));child.start();child.join()
            print('finished',child.exitcode,time.ctime(),flush=True)
            (BASE/'active').rename(BASE/'last')
        time.sleep(1)
