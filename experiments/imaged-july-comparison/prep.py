"""Select cleaned July data and the original solver's predeclared reference fields."""
from pathlib import Path
from zipfile import ZipFile
from scipy.ndimage import gaussian_filter
import numpy as np,json,io
ROOT=Path(__file__).resolve().parent
WITH=[0,50,100,200,500,1000]
W=np.s_[648:832,416:596]
def prepare():
    with ZipFile(ROOT.parent/'imaged-stopping-models.zip') as z:
        seen=[]
        for k in range(4):
            path=ROOT/'inputs'/f'fold{k}'
            path.mkdir(exist_ok=True,parents=True)
            for name in ['observed.npy','kxy.npy','meta.json']:
                (path/name).write_bytes(z.read(f'fold{k}/'+name))
            m=json.loads((path/'meta.json').read_text())
            assert len(m['fit'])==97 and len(m['withhold'])==32 and len(set(m['fit']+m['withhold']))==129
            assert m['fit'][0]=='imG-00-00.npy' and not any(n.startswith('imG-03-') for n in m['fit']+m['withhold'])
            seen+=m['withhold']
            dest=ROOT/'results'/f'fold{k}'/'SN'
            dest.mkdir(exist_ok=True,parents=True)
            for n in WITH:
                (dest/f'{n:04}.npz').write_bytes(z.read(f'fold{k}/step{n:04d}/fit.npz'))
            a=abs(np.load(dest/'0000.npz')['object'])
            w=np.sqrt((a[W].astype(float)**2).mean())
            s=gaussian_filter(np.minimum(a.astype(float),w),sigma=5.,mode='reflect').astype('float32')
            np.save(path/'smooth.npy',s)
            print('fold',k,'white',w,'smooth range',s.min(),s.max())
        assert len(seen)==len(set(seen))==128
if __name__=='__main__':prepare()
