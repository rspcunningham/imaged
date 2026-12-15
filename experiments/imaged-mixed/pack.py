from common import *
import zipfile,pandas as pd
def verify():
    data=json.loads((RES/'manifest.json').read_text())
    assert data['steps']==2048
    assert len({(RES/f'inputs{i}.txt').read_text() for i in [0,4]})==1
    for arm in ARMS:
        assert data['weights'][arm]==sha(RES/(arm+'.pt'))
        l=pd.read_csv(RES/(arm+'_train.csv'))
        assert l.step.iloc[-1]==2048 and l.batch_hash.iloc[-1]==data['input_sha256']
    for name,count in [('pairs',512),('routes',256),('pair_summary',4),('july',4),('charts',132),
                ('by_setup',128),('chart_summary',8),('invariance',20),('other',128),('deletions',256),('angle',768),('rotated',2048),('rotation_summary',16),('overlap',128),('queries',128),('axis_summary',16),('signs',512)]:
        d=pd.read_csv(RES/(name+'.csv'))
        assert len(d)==count,(name,len(d))
        assert np.isfinite(d.select_dtypes(include='number').to_numpy()).all()
    with np.load(RES/'pair_images.npz') as p:
        with np.load(DIR/'results/direction-128.npz') as t:assert np.array_equal(t['amplitude'],p['target'])
        for arm in ARMS:assert p[arm].shape==(128,2,48,48)
    for f in ['Rings','Spiral','July','Pairs','Details','Validation','Learning','Rotated','Nominal','Rotations','Queries','Deletion','Proposal']:
        assert (RES/(f+'.png')).stat().st_size>10000
    assert (RES/'compare.html').stat().st_size>5000000
    print('Verified matched inputs, weights, test counts, figures and finite results.')
def archive():
    verify()
    dest=BASE.parent/'Imaged-mixed-replay.zip'
    paths=list(BASE.glob('*.py'))+list(BASE.glob('*.md'))+[BASE/s for s in ['env.sh','start.sh','replay.sh','rotations.sh','viewer.in.html','check_viewer.js']]
    paths+=list(BASE.glob('*.log'))
    paths+=[p for p in RES.iterdir() if p.suffix in ('.json','.txt','.pt','.csv','.png') and '-full' not in p.name]
    items={str(p.relative_to(BASE)):p.read_bytes() for p in paths}
    legacy=DIR/'reference' if (DIR/'reference').exists() else BASE.parent/'imaged-local-views'
    for name in ['optics.py','challenge.py','pairs.py','sets.py','charts.py','paper.py','local.cpp','results/fit/alt.pt','results/alt.sha256',
            'results/frozen.csv','results/per_setup.csv','results/direction-128.npz','results/validation.csv','results/pair_summary.csv',
            'results/july.csv','results/transfer_summary.csv','results/july_transfer.csv','results/chart_summary.csv','results/scenes.csv']:
        items['parent/'+name]=(DIR/name).read_bytes()
    # The replay keeps earlier experiment dependencies inside parent/ so no previous
    # experiment is overwritten. Only the path to the existing repo siblings changes.
    items['parent/optics.py']=items['parent/optics.py'].replace(b'P=D.parent\n',b'P=D.parent.parent\n')
    for name in ['prior/test_setups.npy','prior/spirals.npy','prior/setups.npy','out/frozen.json','fit/point.pt']:
        items['parent/reference/'+name]=(legacy/name).read_bytes()
    items['build.sh']=b"""#!/bin/bash
set -eu
cd "$(dirname "$0")"
g++ -std=c++17 -fopenmp -ffast-math -march=native -mprefer-vector-width=512 -fPIC -shared -O3 parent/local.cpp -o parent/local.so
"""
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        manifest=[]
        for key,data in sorted(items.items()):
            manifest.append(hashlib.sha256(data).hexdigest()+'  '+key+'\n')
            z.writestr('imaged-mixed/'+key,data)
        z.writestr('imaged-mixed/SHA256SUMS',''.join(manifest))
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        for rec in manifest:
            digest,name=rec.rstrip().split('  ',1)
            assert hashlib.sha256(z.read('imaged-mixed/'+name)).hexdigest()==digest
    print('Verified archive',dest,len(items),dest.stat().st_size)
if __name__=='__main__':archive()
