"""Package the experiment with previous coordinate baselines and verify recorded outputs."""
from paper import *
import zipfile,hashlib,json,pandas as pd
def digest(data):return hashlib.sha256(data).hexdigest()
def check():
    assert int((O/'fit/step').read_text())==10000
    assert np.array_equal(np.loadtxt(O/'fit/counts.csv'),np.loadtxt(PRE/'prior/counts.csv'))
    assert digest((O/'fit/alt.pt').read_bytes())==(O/'alt.sha256').read_text().split()[0]
    assert json.loads((PRE/'out/frozen.json').read_text())['point']==digest((PRE/'fit/point.pt').read_bytes())
    assert pd.read_csv(O/'tune_point_alt.csv').step.iloc[-1]==2048
    for name,n in [('frozen',640),('trained',256),('pair_summary',7),('test_pairs',128),('alt_charts',33),('alt_probes',224),
            ('alt_deletion',64),('alt_invariance',5),('alt_other',32),('alt_other_direction',96),('route_frozen',128),
            ('route_trained',128),('per_setup',160),('chart_summary',10),('july',5),('transfer',64),('july_transfer',4)]:
        a=pd.read_csv(O/(name+'.csv'))
        assert len(a)==n,(name,len(a))
        assert np.isfinite(a.select_dtypes(include='number').to_numpy()).all(),name
    cases=pd.read_csv(O/'pair_summary.csv').set_index(['stage','model'])
    assert abs(cases.loc[('frozen','blind'),'accuracy']-.5)<1e-8
    assert cases.loc[('frozen','calibrated'),'rmse']<1.e-5
    routes=pd.read_csv(O/'route_summary.csv')
    for row in routes.itertuples():
        assert np.isclose(cases.loc[(row.stage,'alt'),'contrast'],row.early+row.late)
    assert pd.read_csv(O/'alt_invariance.csv').permutation_max.max()<1e-4
    for name in ['Rings','Rotated','Spiral','Nominal','July','Training','July-transfer','Details','Scores','Pairs','Difference']:
        assert (O/(name+'.png')).stat().st_size>10000
    assert (O/'explore.html').stat().st_size>100000
    print('Validated frozen weights, training, pair tests, charts and transfer')
def package():
    check()
    archive=D.parent/'Imaged-direction-replay.zip'
    ref=['fit/train.csv','fit/point.pt','fit/local.pt','prior/setups.npy','prior/counts.csv','prior/test_setups.npy','prior/spirals.npy',
         'out/frozen.json','out/charts.csv','out/deletion.csv','out/other.csv','out/other_direction.csv','out/july.csv','out/probes.csv']
    entries={'reference/'+name:PRE/name for name in ref}
    files=[p for p in D.glob('*.py') if p.name not in ('cost.py',)]
    files.extend(p for p in D.glob('*.md') if p.name!='chart_notes.md');files.extend(D.glob('*.log'))
    files.append(O/'direction-128.npz')
    files.extend([D/i for i in ('build.sh','train.sh','env.sh','replay.sh','explorer.html.in','check_explorer.js')])
    files.extend((O/'fit').glob('*'))
    files.extend(p for p in O.iterdir() if p.suffix in ('.json','.csv','.html','.sha256','.png','.pt') and '-full' not in p.name)
    entries.update({str(p.relative_to(D)):p for p in files})
    sums=[]
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for name,p in sorted(entries.items()):
            data=p.read_bytes()
            sums.append(digest(data)+'  '+name+'\n')
            z.writestr('imaged-direction/'+name,data)
        z.writestr('imaged-direction/SHA256SUMS',''.join(sums))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for line in sums:
            sha,nm=line.rstrip().split('  ',1)
            assert sha==digest(z.read('imaged-direction/'+nm))
    print(archive,len(sums),archive.stat().st_size)
if __name__=='__main__':package()
