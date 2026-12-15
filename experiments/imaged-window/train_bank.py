"""Build the large simulation bank in anonymous shared RAM. No chart is read in scene generation."""
from pathlib import Path
import time,os,sys,mmap,multiprocessing as mp,json,hashlib
import numpy as np,torch
from diversity import generate,FAMILIES,G
from render import render,offset
D=Path(__file__).resolve().parent
total=2048
N=144
s_bg=torch.sqrt(offset[:97]+.01)
def allocate(shape):
    return np.ndarray(shape,dtype=np.float16,buffer=mmap.mmap(-1,int(np.prod(shape))*2))
@torch.no_grad()
def sample(i):
    a,p=generate(i)
    x=torch.from_numpy(a);ph=torch.exp(1j*torch.from_numpy(p))
    data=torch.sqrt(render(x,ph)+.01)
    assert torch.isfinite(data).all() and data.min()>0.
    # Store only the residual from the known pedestal so that fp16 keeps dim frames.
    signals[i]=(data-s_bg).half().numpy()
    targets[i]=x.half().numpy()
    err=(torch.from_numpy(signals[i]).float()+s_bg-data).square().mean().sqrt()
    return i,FAMILIES[i%8],hashlib.sha256(a.tobytes()+p.tobytes()).hexdigest(),float(err),float(x.mean()),float(x.std())
if __name__=='__main__':
    torch.set_num_threads(1)
    t=time.perf_counter()
    signals=allocate((total,97,N,N));targets=allocate((total,G,G))
    print('bank size',signals.nbytes+targets.nbytes,flush=True)
    with open(D/'manifest.csv','w') as stream, mp.get_context('fork').Pool(4) as pool:
        stream.write('index,family,sha256,signal_storage_rmse,mean_amp,sd_amp\n')
        for j,res in enumerate(pool.imap(sample,range(total),chunksize=2)):
            stream.write(','.join(map(str,res))+'\n')
            if (j+1)%64==0 or j<3:
                print('generated',j+1,round(time.perf_counter()-t,2),flush=True);stream.flush()
    print('rendering complete',flush=True)
    assert (D/'manifest.csv').read_bytes()==(D.parent/'imaged-direct/manifest.csv').read_bytes() or [s.split(',')[2] for s in (D/'manifest.csv').read_text().splitlines()]==[s.split(',')[2] for s in (D.parent/'imaged-direct/manifest.csv').read_text().splitlines()]
    while os.getenv("WAIT_MODEL") and not (D/'start').exists():time.sleep(1)
    # Let each run use a fresh process, while the bank stays available across runs.
    def execute(key):
        from fit import run
        run(key,torch.from_numpy(signals),torch.from_numpy(targets),s_bg)
    for k in sys.argv[1:] or ['pixel','slide','wide','both']:
        print('begin',k,flush=True)
        child=mp.get_context('fork').Process(target=execute,args=(k,))
        child.start();child.join()
        if child.exitcode:
            print('problem',k,child.exitcode,flush=True)
            if not os.getenv('WAIT_MODEL'):raise RuntimeError(k)
    if os.getenv('WAIT_MODEL'):
        while not (D/'release').exists():
            if (D/'retry').exists():
                for k in (D/'retry').read_text().split():
                    child=mp.get_context('fork').Process(target=execute,args=(k,))
                    child.start();child.join()
                    print('retry finished',k,child.exitcode,flush=True)
                (D/'retry').rename(D/'retried')
            time.sleep(3)
