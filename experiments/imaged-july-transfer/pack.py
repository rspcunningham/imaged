"""Bundle inputs and the small subset of July data required by optional LED checks."""
from common import *
from zipfile import ZipFile,ZIP_DEFLATED
def save():
    with ZipFile(R.parent/'imaged-july-transfer.zip','w',compression=ZIP_DEFLATED,compresslevel=3) as z:
        def add(p):
            if p.is_file() and '__pycache__' not in p.parts:
                z.write(p,p.relative_to(R.parent))
        for p in R.rglob('*'):add(p)
        for p in (J/'vendor').rglob('*'):add(p)
        for p in ['LICENSE','evaluate.py','score.py','mtf_template.json','tables/views.csv']:add(J/p)
        for k in range(4):
            name=f'fold{k}'
            for p in ('observed.npy','meta.json','kxy.npy'):add(J/'inputs'/name/p)
            add(J/'results'/name/'SN'/'1000.npz')
    with ZipFile(R.parent/'imaged-july-transfer.zip') as z:
        assert z.testzip() is None
        print('Verified',len(z.namelist()),'files')
if __name__=='__main__':save()
