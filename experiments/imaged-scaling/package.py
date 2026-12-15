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
add('imaged-scaling','*.py','*.sh','*.js','*.html','*.txt','*.md','*.csv','*_at*.pt','*.log','stats8192.pt','*/*.csv','*/frozen.json','*/white.txt')
add('imaged-direct','manifest.csv','direct_counts.csv','frozen.json','independent.csv','syn_cnn.npy','syn_transformer.npy','july_cnn.npy','july_transformer.npy','july_grid.csv','grid.csv')
add('imaged-inverse-demo','LICENSE','reconstruct.py','score_chart.py','*.pt','split.json','chart.json','views.npy','target.npy')
add('imaged-july-whole','observations.npy')
add('imaged-synthetic','kxy.npy')
add('imaged-july-factorial','vendor/**/*','evaldata/bf.csv','evaldata/recon.csv')
add('.','Scaling-*.png')
files=sorted(set(files))
digests=''
path=P/'Scaling-replay.zip'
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
