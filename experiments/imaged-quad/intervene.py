"""Direct interventions on the extra features only. Identical old embeddings throughout."""
from evaluate import *
def test():
    torch.set_num_threads(1)
    s=[setup_pair(100000+i) for i in range(128)]
    models={a:load_arm(a) for a in 'QD'}
    @torch.inference_mode()
    def infer(inp):
        deg,index,net,arm,op=inp
        x,k,y=map(np.stack,zip(*[turn(a,deg) for a in s[index:index+4]]))
        obs=(torch.from_numpy(np.repeat(x,2,axis=0))+.01).sqrt()
        coords=torch.from_numpy(k.reshape(-1,97,2))
        z=prior.inner(net,obs,coords).clamp(0,1).numpy()
        out=[]
        for j in range(4):
            r=prior.compare(z[2*j:2*j+2],y[j])
            out.append(dict(arm=arm,mode=op,angle=deg,seed=100000+index+j,**{a:r[a] for a in ['projection','blind_mse','delta_mse','correct']}))
        return out
    rows=[]
    with ThreadPoolExecutor(int(os.environ.get('EVAL_THREADS',4))) as pool:
        for op in ('cross','axis','invert'):
            for a,m in models.items():m.geo[0].drop=op
            jobs=[(angle,i,net,a,op) for angle in (0,45) for i in range(0,128,4) for a,net in models.items()]
            for batch in pool.map(infer,jobs):rows.extend(batch)
            print('feature intervention',op,flush=True)
    write('intervention',rows)
if __name__=='__main__':test()
