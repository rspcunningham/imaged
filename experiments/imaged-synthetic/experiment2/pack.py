"""Share the inputs, sources, saved fields and independent checks."""
from pathlib import Path
import zipfile
ROOT=Path(__file__).resolve().parent.parent
archive=ROOT.parent/'imaged-halo-experiment2.zip'
items=[ROOT/k for k in ['target.py','run.py','measurement.npz','kxy.npy','split.json','chart.json','truth.npz','metrics.py','LICENSE']]
items.extend(ROOT/'fits/A'/f'{n:04d}.npz' for n in (0,20,50,100,200,500,1000))
items.extend(k for k in sorted((ROOT/'experiment2').rglob('*')) if k.is_file() and not {'__pycache__','.git'}&set(k.parts) and k.suffix not in ['.so','.pyc'])
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    for k in items:z.write(k,k.relative_to(ROOT))
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    print('verified',archive,archive.stat().st_size,'bytes',len(z.namelist()),'files')
