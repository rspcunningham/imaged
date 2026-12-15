"""Archive readable analysis, optional complete set of fit inputs and saved fields."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import sys
D=Path(__file__).resolve().parent
J=D.parent/'imaged-july-comparison'
def pack(full):
    target=D.parent/('imaged-july-radiometry'+('-full' if full else '')+'.zip')
    with ZipFile(target,'w',compression=ZIP_DEFLATED,compresslevel=2) as z:
        def add(p):
            if p.is_file() and '__pycache__' not in p.parts:z.write(p,p.relative_to(D.parent))
        for p in D.rglob('*'):
            if p.suffix in ('.tmp','.log') or p.name in ['checkpoints.sh','small.py']:continue
            if 'cache' in p.parts and p.suffix!='.json':continue
            if p.suffix=='.npz' and not full:continue
            add(p)
        for sibling in ["imaged-july-comparison","imaged-july-transfer","imaged-reference-test"]:
            add(D.parent/sibling/"README.md")
        if full:
            for p in (J/'vendor').rglob('*'):add(p)
            for name in ['model.py','fit.py','assess.py','local.py','evaluate.py','score.py','LICENSE','mtf_template.json',
                        'build.sh','fast.cpp','tables/views.csv','tables/summary.csv']:add(J/name)
            for k in range(4):
                for f in ('kxy.npy','meta.json','observed.npy'):add(J/'inputs'/f'fold{k}'/f)
                for n in [0,200,500,1000]:add(J/'results'/f'fold{k}'/'SN'/f'{n:04d}.npz')
    with ZipFile(target) as z:
        assert z.testzip() is None
        print(target,len(z.namelist()),'files',target.stat().st_size,flush=True)
if __name__=='__main__':
    pack(False)
    if '--full' in sys.argv:pack(True)
