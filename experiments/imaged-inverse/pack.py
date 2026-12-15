from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
d=Path(__file__).resolve().parent
root=d.parent
s=root/'imaged-synthetic'
e=s/'experiment2'
files=[x for x in d.iterdir() if x.is_file()]
files += [s/'experiment1'/'README.md']
files += [s/n for n in 'LICENSE protocol.md truth.npz measurement.npz kxy.npy split.json chart.json target.py run.py'.split()]
files += [e/n for n in 'start.py fit.py measure.py fast.py calibrate.py build.sh fast.cpp smooth.npy'.split()]
files += [s/'fits'/'A'/f'{n:04}.npz' for n in (0,200,1000)]
files += [e/'fits'/key/'1000.npy' for key in ['native_dg','smooth_dg','smooth_da','native_da']]
files += [x for x in (root/'imaged-july-factorial/vendor').rglob('*') if x.is_file() and '__pycache__' not in x.parts]
dest=root/'imaged-inverse.zip'
with ZipFile(dest,'w',compression=ZIP_DEFLATED,compresslevel=3) as z:
    for f in files:z.write(f,f.relative_to(root))
with ZipFile(dest) as z:assert z.testzip() is None
print(len(files),dest,dest.stat().st_size)
