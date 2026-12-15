from design import *
import zipfile,pandas as pd
def check():
    meta=[json.loads((RES/(k+'.json')).read_text()) for k in ARMS]
    for obj in meta:
        assert obj['steps']==STEPS and obj['parameters']==104984
        assert obj['weights']==sha(RES/(obj['arm']+'.pt'))
    for k,n in [('targets',2),('lights',3),('order',1),('init',1),('weights',6)]:
        assert len({x[k] for x in meta})==n
    for a in range(3):
        assert meta[a]['lights']==meta[a+3]['lights']
        for t in (0,3):assert meta[a+t]['targets']==meta[t]['targets']
    for key,count in [('other',192),('pairs',3072),('charts',342),('real',6),('stripes',672),('per_setup',336),('summary',24),('axis',48),('checks',42),('scenes',N),('validation',18),('july',6),('rotation_summary',24)]:
        arr=pd.read_csv(RES/(key+'.csv'))
        assert len(arr)==count,(key,len(arr))
        assert np.isfinite(arr.select_dtypes(include='number').to_numpy()).all(),key
    assert (RES/'Compare.html').stat().st_size>1.e6
    for key in ['July','Details','Rings','Disk','Spiral','Angles','Nominal','Training','Turned','Deletion','Rotation','Scores','Transfer','Curves','PairScores']:
        assert (RES/(key+'.png')).stat().st_size>10000
    print('Verified match across runs, final weights, scores, record counts and key plots.')
def archive(test=False):
    if not test:check()
    dest=ROOT.parent/('imaged-six-preflight.zip' if test else 'Imaged-six-replay.zip')
    files=[f for f in ROOT.iterdir() if f.suffix in ('.md','.py','.sh','.js','.html','.log')]
    files.extend(f for f in RES.iterdir() if f.suffix in ('.pt','.csv','.png','.json') and '-full' not in f.name)
    content={str(p.relative_to(ROOT)):p.read_bytes() for p in files}
    for name in ['optics.py','challenge.py','pairs.py','sets.py','charts.py','paper.py','local.cpp','results/frozen.csv','results/per_setup.csv','results/direction-128.npz']:
        content['parent/'+name]=(DIR/name).read_bytes()
    content['parent/optics.py']=content['parent/optics.py'].replace(b'P=D.parent\n',b'P=D.parent.parent\n')
    ref=DIR/'reference' if (DIR/'reference').exists() else BASE/'imaged-local-views'
    for name in ['prior/test_setups.npy','prior/spirals.npy','prior/setups.npy','out/frozen.json','fit/point.pt']:
        content['parent/reference/'+name]=(ref/name).read_bytes()
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        manifest=[]
        for name,data in sorted(content.items()):
            z.writestr('imaged-six/'+name,data)
            manifest.append(hashlib.sha256(data).hexdigest()+'  '+name+'\n')
        z.writestr('imaged-six/SHA256SUMS',''.join(manifest))
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        for rec in manifest:
            digest,name=rec.rstrip().split('  ',1)
            assert hashlib.sha256(z.read('imaged-six/'+name)).hexdigest()==digest
    print('Verified',len(content),'files',dest,dest.stat().st_size)
if __name__=='__main__':archive('--test' in sys.argv)
