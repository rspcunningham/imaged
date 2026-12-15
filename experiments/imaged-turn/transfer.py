"""Fresh evaluation with the same objects at random angles for the two pair layouts."""
from evaluate import *
from diskpairs import draw

def transfer(nets):
    ang=np.random.default_rng(447766).uniform(-180,180,size=128)
    @torch.inference_mode()
    def score(i):
        rows=[]; selected=[]
        for idx in range(i,i+4):
            seed=320000+idx
            v,k,t=turn(setup_pair(seed),ang[idx])
            a,b,c,info=draw(seed,np.deg2rad(ang[idx]),24)
            np.testing.assert_array_equal(t,c)
            for kind,x,q in [('symmetric',v,k),('disk',a,b)]:
                selected.append((seed,ang[idx],kind,x,q,t))
        xx=(torch.from_numpy(np.stack([v[3] for v in selected for _ in range(2)]))+.01).sqrt()
        kk=torch.from_numpy(np.concatenate([v[4] for v in selected]))
        rng=np.random.default_rng(441180+i)
        signs=torch.from_numpy(rng.choice(np.array([-1,1],'f'),size=(len(selected),97,2)).repeat(2,axis=0))
        for name,net in nets.items():
            for mode,coords in [('true',kk),('sign_scramble',kk*signs)]:
                out=prior.inner(net,xx,coords).clamp(0,1).numpy()
                for j,(seed,angle,kind,x,q,y) in enumerate(selected):
                    rows.append(dict(seed=seed,angle=angle,layout=kind,model=name,mode=mode,**prior.compare(out[2*j:2*j+2],y)))
        return rows
    with ThreadPoolExecutor(int(os.environ.get('EVAL_THREADS',4))) as pool:
        write('fresh',[row for block in pool.map(score,range(0,len(ang),4)) for row in block])
if __name__=='__main__':
    torch.set_num_threads(1)
    verify();transfer(load());print('Fresh pairs checked.')
