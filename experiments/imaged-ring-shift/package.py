"""Build full and lightweight downloads. Retain all sources in both."""
from pathlib import Path
import zipfile,ast,re,hashlib
r=Path(__file__).resolve().parent
for f in r.glob('*.py'):ast.parse(f.read_text())
for name in ('README.md','reproduce.md','methods.md'):
    for href in re.findall(r'\]\(([^)]+)\)',(r/name).read_text()):
        if not href.startswith('http'):assert (r/href).exists(),href
for suffix in ('','-full'):
    out=r.parent/(r.name+suffix+'.zip')
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for f in sorted(r.rglob('*')):
            rel=f.relative_to(r)
            if not f.is_file() or '__pycache__' in f.parts or f.suffix in ('.so','.pyc'):continue
            if rel.parts[0] in ('cache','logs'):continue
            if not suffix and rel.parts[0] in ('data','results') and f.suffix=='.npz':continue
            z.write(f,arcname=r.name+'/'+str(rel))
        gibbs=r.parent/'imaged-july-gibbs'
        for f in sorted(gibbs.rglob('*')):
            if f.is_file() and f.suffix not in ('.log','.pyc'):
                z.write(f,arcname=gibbs.name+'/'+str(f.relative_to(gibbs)))
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None
        assert r.name+'/viewer.html' in z.namelist()
        if suffix:assert len([v for v in z.namelist() if '/results/' in v and v.endswith('.npz')])==90
    with out.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    out.with_suffix('.zip.sha256').write_text(sha+'  '+out.name+'\n')
    print(out.name,out.stat().st_size,sha,flush=True)
