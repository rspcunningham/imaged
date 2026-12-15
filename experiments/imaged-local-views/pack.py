from pathlib import Path
import zipfile,hashlib,json
import numpy as np,pandas as pd
D=Path(__file__).resolve().parent
O=D/'out';F=D/'fit'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def validate():
    h=json.loads((O/'frozen.json').read_text())
    train=pd.read_csv(F/'train.csv')
    assert int(train.step.iloc[-1])==10000 and len(train)==104 and train.nseen.iloc[-1]==2048
    assert np.isfinite(train.to_numpy()).all()
    assert np.loadtxt(F/'counts.csv').sum()==40000
    for name in ['point','local']:assert digest(F/(name+'.pt'))==h[name]
    assert digest(D/'prior/attention.pt')==h['attention']
    for fn,n in [('charts',165),('deletion',320),('other',160),('other_direction',288),('probes',448),('july',5),('invariance',15),('summary',10)]:
        tab=pd.read_csv(O/(fn+'.csv'))
        assert len(tab)==n,(fn,len(tab))
        assert np.isfinite(tab.select_dtypes(include='number').to_numpy()).all()
    v=pd.read_csv(O/'invariance.csv')
    assert v.shift_max.max()<.0001 and v.permutation_max.max()<.0001
    for fn in ['Spiral','July','Synthetic','Details','Paired','Deletion','Filters','Directions','Nominal','Rotated']:
        assert (O/(fn+'.png')).stat().st_size>10000
    print('Verified scores, frozen weights, training completion and numerical checks.')
def pack():
    validate()
    files=[D/s for s in ['METHODS.md','env.sh','build.sh','start.sh','replay.sh','compare.template','test_viewer.js','bank.log','eval.log','check.log','measure.log']]
    if (D/'RESULTS.md').exists():files.append(D/'RESULTS.md')
    files+=sorted(p for p in D.glob('*.py') if p.name!='preflight.py')
    files+=sorted(F.glob('*'))+sorted((D/'prior').glob('*'))+sorted(O.glob('*.csv'))+[O/'frozen.json',O/'kernels.npz']
    files+=sorted(p for p in O.glob('*.png') if '-full' not in p.name)
    dest=D.parent/'Imaged-local-views-replay.zip'
    manifest=''.join(digest(f)+'  '+str(f.relative_to(D))+'\n' for f in files)
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as archive:
        for p in files:archive.write(p,str(p.relative_to(D.parent)))
        archive.writestr(D.name+'/SHA256SUMS',manifest)
    with zipfile.ZipFile(dest) as archive:assert archive.testzip() is None
    print(dest,dest.stat().st_size)
if __name__=='__main__':pack()
