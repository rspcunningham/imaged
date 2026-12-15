"""Re-evaluate checkpoints with the original ImAGeD model, including the reserved LEDs."""
from calibrate import *
from run import optics, test_loss, RINGS
import csv,argparse
def main(final=False):
    fwheld=optics(model.window)
    cache=P/'tables/detail'
    cache.mkdir(exist_ok=True)
    views=[];summary=[]
    for folder in sorted((P/'fits').glob('*_*')):
        start,method=folder.name.split('_')
        for n in (0,20,50,200,500,1000):
            path=folder/f'{n:04}.npy'
            if not path.exists():
                if final:raise ValueError(path)
                continue
            out=cache/f'{folder.name}_{n:04}.npz'
            if not out.exists() or out.stat().st_mtime<path.stat().st_mtime:
                a=torch.from_numpy(np.load(path))[None]
                with torch.no_grad():
                    train=objective(a)
                    _,held=test_loss(a*ph,pu,fwheld,data)
                np.savez(out,held=held.numpy(),train=float(train))
            entry=dict(np.load(out))
            trace=np.loadtxt(folder/'trace.csv',delimiter=',',skiprows=1,usecols=(0,1),ndmin=2)
            fast_loss=trace[n,1]
            assert trace[n,0]==n
            rel=abs(fast_loss/entry['train'].item()-1.)
            key=dict(start=start,method=method,step=n)
            summary.append(dict(**key,original_solver=entry['train'].item(),accelerated=fast_loss,
                rel_diff=rel,held=entry['held'].mean()))
            for j,v in enumerate(entry['held']):
                views.append(dict(**key,test_index=j,ring=int(RINGS[97+j]),held=v))
            print(folder.name,n,'torch vs fftw %.4g held %.6g'%(rel,float(entry['held'].mean())),flush=True)
    for k,rows in [('validation',summary),('held_led',views)]:
        with (P/'tables'/f'{k}.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--final',action='store_true')
    main(ap.parse_args().final)
