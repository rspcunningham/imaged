"""Re-estimate the tilt from the predicted bright-field images after each replay."""
from project import *
@torch.no_grad()
def predict(dest):
    folder=J/'inputs'/'fold0'
    m=json.loads((folder/'meta.json').read_text())
    files=m['fit']+m['withhold']
    ids=[files.index(f'imG-{r:02}-{i:02}.npy') for r,n in [(1,8),(2,12)] for i in range(n)]
    d=torch.from_numpy(np.load(folder/'kxy.npy')[:,ids].copy()); fw=model(d)
    out={'d':(d*224).numpy()}
    for name,src in [('standard',J/'results'/'fold0'/'SN'),('plus',ROOT/'states'/'plus'),('minus',ROOT/'states'/'minus')]:
        for n in [0,200]:
            f=np.load(src/f'{n:04}.npz')
            z=torch.from_numpy(f['object']);p=torch.from_numpy(f['pupil'])
            out[f'{name}_{n}']=read(fw,spec(fw,z)*p)
    dest.mkdir(exist_ok=True,parents=True)
    np.savez(dest/'transfer.npz',**out)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--cache',type=Path,default=ROOT/'cache')
    predict(parser.parse_args().cache)
