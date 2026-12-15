from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
D=Path(__file__).resolve().parent
P=D.parent
J=P/'imaged-july-comparison'
F=P/'imaged-july-factorial'
files=[f for f in D.iterdir() if f.is_file() and f.suffix in ['.png','.md','.py','.sh','.npy','.npz','.json','.csv','.txt']]
for m in ['original','network_gd','original_gd','network_adam']:
    files+=[D/m/'trace.csv']+[D/m/f'{n:04d}.npz' for n in [0,200,500,1000]]
files+=[P/'imaged-inverse-demo'/n for n in ['reconstruct.py','split.json','large_long_10000.pt','views.npy','LICENSE']]
files+=[P/'imaged-inverse-large'/'large10.npy']
files+=[F/n for n in 'metrics.py straightness.py arcs.py local.py score.py evaluate.py mtf_template.json evaldata/recon.csv evaldata/bf.csv'.split()]
files+=[J/n for n in 'model.py fit.py fast.cpp build.sh evaluate.py local.py score.py mtf_template.json tables/reference_scores.csv LICENSE'.split()]
files+=[J/'results/fold0/SN'/f'{n:04d}.npz' for n in [0,200,500,1000]]
files+=[J/'inputs/fold0'/n for n in ['kxy.npy','observed.npy','meta.json']]
files+=[f for f in (J/'vendor').rglob('*') if f.is_file() and '__pycache__' not in f.parts]
dest=P/'imaged-july-inverse.zip'
with ZipFile(dest,'w',compression=ZIP_DEFLATED,compresslevel=2) as z:
    for f in sorted(files):z.write(f,f.relative_to(P))
with ZipFile(dest) as z:assert z.testzip() is None
print(len(files),'files',dest,dest.stat().st_size)
