"""Portable subset for the larger learned inverse study."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
d=Path(__file__).resolve().parent
root=d.parent
s=root/'imaged-synthetic'
e=s/'experiment2'
p=root/'imaged-inverse'
files=[x for x in d.iterdir() if x.is_file() and x.suffix in ('.png','.py','.md','.sh','.csv','.npy','.pt','.txt','.log')]
files += [p/n for n in 'model.py samples.py learn.py inverse.pt learned.npy dg_1000.npy evaluation.csv'.split()]
files += [s/n for n in 'LICENSE protocol.md truth.npz measurement.npz kxy.npy split.json chart.json target.py run.py fits/A/1000.npz'.split()]
files += [e/n for n in 'measure.py fast.py calibrate.py build.sh fast.cpp smooth.npy fits/smooth_dg/1000.npy'.split()]
files += [x for x in (root/'imaged-july-factorial/vendor').rglob('*') if x.is_file() and '__pycache__' not in x.parts]
dest=root/'imaged-inverse-large.zip'
with ZipFile(dest,'w',compression=ZIP_DEFLATED,compresslevel=3) as z:
    for f in sorted(files):z.write(f,f.relative_to(root))
with ZipFile(dest) as z:assert z.testzip() is None
print(len(files),dest,dest.stat().st_size)
