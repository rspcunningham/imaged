"""Check whether fitting only the diagnostic pairs still transfers to the ordinary chart."""
from charts import *
@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    nets={}
    for name in ('point','alt'):
        net=model(name).eval()
        net.load_state_dict(torch.load(O/(name+'_tuned.pt'),map_location='cpu',weights_only=True))
        nets[name]=net
    truth=np.load(P/'imaged-synthetic/truth.npz')
    a,p=truth['amplitude'],truth['phase']
    tab=np.load(PRE/'prior/test_setups.npy')
    @torch.inference_mode()
    def one(i):
        if i==32:
            y=torch.from_numpy(np.load(P/'imaged-july-whole/observations.npy'))
            stats=[];panels={}
            for name,net in nets.items():
                pred=predict(net,y,K0)
                w,r=jscore(pred)
                stats.append(dict(model=name,white=w,rim=r))
                panels[name]=np.rint(np.clip(pred[72:1372,224:1184]*255/(2*np.sqrt(w)),0,255)).astype('u1')
                panels[name+'_bars']=pred[932:1004,600:720]
            np.savez_compressed(O/'july_specialized.npz',**panels)
            write('tuned_july_raw.csv',stats)
            return []
        kind='spiral' if i>=24 else 'aligned' if i<12 else 'rotate'
        seed=923900+i-24 if i>=24 else 592300+i
        k,c,ab=camera_setup(kind,seed)
        np.testing.assert_array_equal(params(k,c,ab),tab[i])
        y=simulate(a,p,k,c,ab)
        rows=[]
        for name,net in nets.items():
            pred=predict(net,y,k)
            rows.append(dict(case=kind,seed=seed,model=name,**score(pred)))
        return rows
    with cf.ThreadPoolExecutor(int(os.environ.get('EVAL_THREADS',4))) as pool:
        write('transfer.csv',[z for row in pool.map(one,[32]+list(range(32))) for z in row])
if __name__=='__main__':run()
