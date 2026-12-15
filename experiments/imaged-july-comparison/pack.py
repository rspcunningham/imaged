"""Archive scripts, numerical results, and optional raw model fields with checksums."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib
R=Path(__file__).resolve().parent
def files(large):
    for p in sorted(R.rglob('*')):
        if not p.is_file():continue
        rel=p.relative_to(R)
        if any(v in ('cache','__pycache__') for v in rel.parts):continue
        if p.suffix in ['.so','.pyc','.tmp']:continue
        if not large and rel.parts[0] in ('inputs','results'):continue
        yield p
def pack(large=False):
    path=R.parent/(R.name+('-full' if large else '')+'.zip')
    assert (R/'README.md').exists() and (R/'viewer.html').exists()
    with ZipFile(path,'w',compression=ZIP_DEFLATED,compresslevel=2,allowZip64=True) as z:
        for p in files(large):
            z.write(p,str(p.relative_to(R.parent)))
    with ZipFile(path) as z:
        assert z.testzip() is None
        print(path,len(z.namelist()),path.stat().st_size,flush=True)
    with path.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    path.with_suffix('.zip.sha256').write_text(sha+'  '+path.name+'\n')
if __name__=='__main__':pack();pack(True)
