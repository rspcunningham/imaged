import csv,os,time,multiprocessing as mp
from common import *
N=2048
K=6
H=24
CACHE=Path(os.getenv('IT_CACHE','/tmp/imaged-transformer-v1'))
def worker_init():
    global cnn,model
    torch.set_num_threads(1)
    cnn=backbone().to(memory_format=torch.channels_last)
    model=Physics(144)
@torch.no_grad()
def one(i):
    a,p=generate(i)
    assert hashlib.sha256(a.tobytes()+p.tobytes()).hexdigest()==manifest[i]['sha256']
    x=torch.from_numpy(a)
    y=model.render(x*torch.exp(1j*torch.from_numpy(p)))
    c=cnn(y[None])[0]
    g=model.grad(c,y)
    # Store normalized input, starting estimate, measurement derivative and truth.
    norm=(((y+.01).sqrt()-cnn.mu[0])/cnn.scale[0])
    stack=torch.cat([pack(c),pack(g.real),pack(g.imag),norm,pack(x)])
    assert stack.shape==(161,144,144) and torch.isfinite(stack).all()
    rng=np.random.default_rng(45000+i)
    v=[]
    for j in range(K):
        t,l=rng.integers(7,144-7-H+1,2)
        v.append(stack[:,t:t+H,l:l+H])
    data[i]=torch.stack(v).half().numpy()
    return i,float(g.real.std()),float(g.imag.std()),float((x-c).square().mean().sqrt())
if __name__=='__main__':
    CACHE.mkdir(exist_ok=True)
    manifest=list(csv.DictReader((L/'manifest.csv').open()))
    torch.set_num_threads(1)
    data=np.lib.format.open_memmap(CACHE/'patches.npy',mode='w+',dtype='float16',shape=(N,K,161,H,H))
    st=time.monotonic()
    with mp.get_context('fork').Pool(4,initializer=worker_init) as pool, (D/'bank.csv').open('w',buffering=1) as f:
        f.write('scene,g_real,g_imag,rmse\n')
        for i,sg,si,e in pool.imap(one,range(N),chunksize=1):
            f.write(f'{i},{sg:.8f},{si:.8f},{e:.7f}\n')
            if i in [0,3,15] or (i+1)%64==0:
                print(i+1,round(time.monotonic()-st,1),sg,si,e,flush=True)
    data.flush()
