"""Build a replay bundle and verify archived file checksums."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
D=Path(__file__).resolve().parent
P=D.parent
files=[]
def add(folder,*patterns):
    for pattern in patterns:
        hits=[f for f in (P/folder).glob(pattern) if f.is_file() and '__pycache__' not in f.parts and not f.name.endswith('.shifts.npy')]
        assert len(hits)>0,pattern
        files.extend(hits)
add('imaged-direct','*.py','*.sh','*.csv','*.npy','*.js','*.html','*.md','*.txt','frozen.json','direct_10000.pt','build.log','evaluation.log')
add('imaged-inverse-large','manifest.csv','large_long_counts.csv','independent_scenes.csv','large_long.csv','large10.npy','train_large.py')
add('imaged-inverse-demo','LICENSE','*.py','*.pt','split.json','chart.json','views.npy','target.npy')
add('imaged-july-whole','observations.npy','network.npy','original/0200.npz','original/1000.npz')
add('imaged-synthetic','truth.npz','fits/A/1000.npz','kxy.npy')
add('imaged-july-factorial','vendor/**/*','evaldata/bf.csv','evaldata/recon.csv')
add('.','One-pass-*.png')
files=sorted(set(files))
digests=''
path=P/'One-pass-replay.zip'
with ZipFile(path,'w',compression=ZIP_DEFLATED,compresslevel=2) as z:
    for f in files:
        key=str(f.relative_to(P))
        z.write(f,key)
        digests+=hashlib.sha256(f.read_bytes()).hexdigest()+'  '+key+'\n'
    z.writestr('SHA256SUMS',digests)
    z.writestr('README.md',(D/'README.md').read_text())
with ZipFile(path,'r') as z:
    assert z.testzip() is None
    for line in z.read('SHA256SUMS').decode().splitlines():
        sha,key=line.split('  ')
        assert sha==hashlib.sha256(z.read(key)).hexdigest()
print('Verified',len(files),'files',path.stat().st_size,'bytes')
