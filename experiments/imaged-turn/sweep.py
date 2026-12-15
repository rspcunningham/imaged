"""Secondary angular profile. Same 128 pairs as the four main angles."""
from evaluate import *
@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    nets={}
    for arm in 'LTV':
        path=OUT/(arm+'.pt')
        if '--wait' in sys.argv:
            while not path.exists():time.sleep(2)
        net=ch.Continuous('point')
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        nets[arm]=net.eval()
    subj=[setup_pair(100000+i) for i in range(128)]
    @torch.inference_mode()
    def step(arg):
        a,i=arg
        obs=[turn(s,a) for s in subj[i:i+4]]
        x,k,y=map(np.stack,zip(*obs))
        imgs=(torch.from_numpy(np.repeat(x,2,axis=0))+.01).sqrt()
        kr=torch.from_numpy(k.reshape(-1,97,2))
        rows=[]
        for arm,net in nets.items():
            out=prior.inner(net,imgs,kr).clamp(0,1).numpy()
            for j,target in enumerate(y):
                rows.append(dict(angle=a,seed=100000+i+j,model=arm,**prior.compare(out[2*j:2*j+2],target)))
        return rows
    begin=time.time()
    with ThreadPoolExecutor(int(os.environ.get('SWEEP_THREADS',3))) as pool:
        rows=[]
        for a in (7.5,15,30,37.5,42,44,46,48,52.5,60,67.5,75,82.5):
            for data in pool.map(step,[(a,i) for i in range(0,128,4)]):rows.extend(data)
            print('sweep',a,round(time.time()-begin,1),flush=True)
        write('sweep',rows)
if __name__=='__main__':run()
