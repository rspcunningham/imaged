from pathlib import Path
import zipfile,hashlib
import numpy as np,pandas as pd
import json
D=Path(__file__).resolve().parent
O=D/'out';F=D/'fit'
def h(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def validate():
    dig=json.loads((O/'frozen.json').read_text())
    steps=pd.read_csv(F/'train.csv')
    assert steps.iloc[-1]['step']==10000 and steps.iloc[-1].nseen==2048
    counts=np.loadtxt(F/'counts.csv')
    assert counts.min()>0 and counts.sum()==40000
    assert len(steps)==104 and np.isfinite(steps.to_numpy()).all()
    for name in ('linear','nonlinear','attention'):assert h(F/(name+'.pt'))==dig[name]
    for file,total in [('charts',165),('other',160),('probes',288),('deletion',240),('invariance',15),('july',5),('summary',5),('spiral',5),('spiral_probes',168),('spiral_deletion',80)]:
        df=pd.read_csv(O/(file+'.csv'))
        assert len(df)==total,(file,len(df))
        assert np.isfinite(df.select_dtypes(include='number').to_numpy()).all()
    df=pd.read_csv(O/'charts.csv')
    assert df.groupby('seed').size().eq(5).all()
    m0=np.load(D/'setups.npy');m1=np.load(O/'test_setups.npy')
    assert m0.shape==(2048,198) and m1.shape==(32,198)
    assert len(np.unique(np.concatenate([m0,m1]),axis=0))==2080
    assert np.array_equal(m1[24:,4:].reshape(8,97,2).astype(np.float32),np.load(D/'spirals.npy'))
    fs=pd.read_csv(O/'invariance.csv')
    assert fs.shift_max.max()<.0001 and fs.permutation_max.max()<.0001
    assert len(list(O.glob('*display.npz')))==32
    for k in ['July','Synthetic','Coordinates','Transfer','Nominal','Rotated','Spiral','Details']:
        assert (O/(k+'.png')).stat().st_size>10000
    print('All consistency checks passed.')
def pack():
    validate()
    files=[D/fn for fn in ['METHODS.md','env.sh','build.sh','final.sh','compare.template','test_viewer.js','bank.log','results.log','eval.log','check.log','spirals.npy','setups.npy']]
    files+=sorted(D.glob('*.py'))+sorted(F.glob('*'))+sorted(O.glob('*.csv'))+[O/'frozen.json',O/'test_setups.npy']
    files+=sorted(f for f in O.glob('*.png') if not f.name.endswith('-full.png'))
    if (D/'RESULTS.md').exists():files.append(D/'RESULTS.md')
    relative=[f.relative_to(D.parent) for f in files]
    assert len(set(relative))==len(files)
    sums=''.join(h(f)+'  '+str(f.relative_to(D))+'\n' for f in files)
    dest=D.parent/'Imaged-continuous-replay.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for f,name in zip(files,relative):z.write(f,str(name))
        z.writestr(D.name+'/SHA256SUMS',sums)
    with zipfile.ZipFile(dest) as z:assert z.testzip() is None
    print(dest,len(files),dest.stat().st_size)
if __name__=='__main__':pack()
