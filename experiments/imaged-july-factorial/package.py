"""Build the study and self-contained replay bundles."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
import hashlib
d=Path(__file__).resolve().parent
assert (d/'tables/verification.json').exists()
data=[]
for f in sorted(d.rglob('*')):
    if not f.is_file():continue
    rel=f.relative_to(d); part=rel.parts[0]
    if '__pycache__' in rel.parts or rel.name in ['test.py','gradient-test.txt','fast_core.so','preview.png','queue.sh']:continue
    if part in ['fits','separation'] and not (rel.name=='trace.csv' or f.suffix=='.npz' or (part=='separation' and f.suffix=='.check')):continue
    if part=='logs' and (not rel.suffix=='.log' or f.stat().st_size==0):continue
    if rel.name.startswith('.') or rel.name.startswith('tmp'):continue
    data.append(f)
for mode in ['','-full']:
    dest=d.parent/f'{d.name}{mode}.zip'
    with ZipFile(dest,'w',compression=ZIP_DEFLATED,compresslevel=3) as z:
        for f in data:
            if mode=='' and (f.name=='observed.npy' or f.suffix=='.npz'):continue
            comp=ZIP_STORED if f.suffix in ('.npz','.png') or f.name=='observed.npy' else ZIP_DEFLATED
            z.write(f,f.relative_to(d.parent),compress_type=comp)
    with ZipFile(dest) as z:
        assert z.testzip() is None
        if mode:
            assert len([fn for fn in z.namelist() if fn.endswith('.npz')])==124
    with dest.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
    dest.with_suffix('.zip.sha256').write_text(f'{h}  {dest.name}\n')
    print(dest,dest.stat().st_size,h,flush=True)
