"""Matched model controls for the empirical spectral arc displacement diagnostic."""
from project import *
@torch.no_grad()
def generate(dest):
    folder=J/'inputs'/'fold0';m=json.loads((folder/'meta.json').read_text())
    files=m['fit']+m['withhold']
    ids=[files.index(f'imG-{r:02}-{i:02}.npy') for r,n in [(1,8),(2,12)] for i in range(n)]
    d=torch.from_numpy(np.load(folder/'kxy.npy')[:,ids].copy())
    out={'d':(d*224).numpy()}
    for (dx,dy) in [(0,0),(-5,-4),(5,4)]:
        fw=model(d+torch.tensor([[dx],[dy]])/224)
        for n in [200,1000]:
            fit=np.load(J/'results'/'fold0'/'SN'/f'{n:04}.npz')
            z=torch.from_numpy(fit['object'])
            p=torch.from_numpy(fit['pupil'])
            a=read(fw,spec(fw,z)*p)
            out[f'{n}_{dx}_{dy}']=a
    dest.mkdir(exist_ok=True,parents=True)
    np.savez(dest/'control.npz',**out)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--cache',type=Path,default=ROOT/'cache')
    generate(parser.parse_args().cache)
