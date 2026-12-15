"""Use unmodified ImAGeD on frozen controls. Save raw predictions on held-out LEDs."""
from project import *
sys.path.insert(0,str(J))
from model import exact
@torch.no_grad()
def main(dest,k=0):
    suffix='' if k==0 else f'_fold{k}'
    folder=J/'inputs'/f'fold{k}'
    d=torch.from_numpy(np.load(folder/'kxy.npy'))
    y=torch.from_numpy(np.load(folder/'observed.npy'))
    fw=model(d[:,:97]);test=model(d[:,97:])
    for name,dir in [('standard',J/'results'/f'fold{k}'/'SN'),('plus',ROOT/'states'/('plus'+suffix)),('minus',ROOT/'states'/'minus')][:2 if k else 3]:
        for n in ([200] if k else [0,200]):
            with np.load(dir/f'{n:04}.npz') as f:
                z,p,g,b=(torch.from_numpy(f[key]) for key in ['object','pupil','gains','offsets'])
                loss=float(exact(fw,(z[None],p[None],g,b),y[:97][None]))
                err=abs(loss/float(f['train_loss'])-1)
                assert err<1e-5
                r=read(test,spec(test,z)*p)
                np.save(dest/f'{name}_{n}{suffix}.npy',r)
                print(name,n,loss,err,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--cache',type=Path,default=ROOT/'cache')
    ap.add_argument('--fold',type=int,default=0)
    args=ap.parse_args();args.cache.mkdir(exist_ok=True,parents=True)
    main(args.cache,args.fold)
