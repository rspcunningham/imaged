"""Archive compact support files and exact metrics alongside all seven fits and their parent."""
from base import *
import zipfile
def package(preflight=False):
    target=HERE.parent/('turn-smoke.zip' if preflight else 'Imaged-rotated-pairs.zip')
    entries={}
    for n in ['base.py','bank.py','fit_turn.py','diskpairs.py','smoke.py','evaluate.py','turn_stats.py','plots_turn.py','viewer.py','viewer.in.html','viewer-test.js','monitor.py','env.sh','transfer.py','start.sh','replay.sh','build.sh','README.md','RESULTS.md','notes.py','angle_plot.py','sweep.py','SESSION.md','control.py','findings.md','signs_summary.py']:
        if preflight and not (HERE/n).exists():continue
        entries[n]=(HERE/n).read_bytes()
    for n in ['design.py','generate_six.py','results/F.pt','results/rotation_summary.csv','results/summary.csv','results/july.csv']:
        entries['support/'+n]=(SIX/n).read_bytes()
    entries['support/design.py']=entries['support/design.py'].replace(b'BASE=ROOT.parent\n',b'BASE=ROOT.parent.parent\n')
    for n in ['pairs.py','paper.py','charts.py','challenge.py','sets.py','optics.py','local.cpp','results/direction-128.npz']:
        entries['support/parent/'+n]=(DIR/n).read_bytes()
    for n in ['optics.py','paper.py']:
        key='support/parent/'+n
        entries[key]=entries[key].replace(b'P=D.parent\n',b'P=D.parent.parent.parent\n')
    for n in ['setups.npy','spirals.npy']:
        entries['support/parent/reference/prior/'+n]=(BASE/'imaged-local-views/prior'/n).read_bytes()
    if not preflight:
        for f in OUT.iterdir():
            if f.suffix in ['.csv','.json','.png'] or f.suffix=='.pt' and len(f.stem)==1:
                entries['results/'+f.name]=f.read_bytes()
        for n in ['bank.log','sweep.log','smoke.log','chart.log','monitor.log','primary.log','pairs.log','fresh.log','transfer.log','summary.log']:
            entries[n]=(HERE/n).read_bytes()
        manifest=json.loads(entries['results/manifest.json'])
        for k in ALL:
            assert hashlib.sha256(entries['results/'+k+'.pt']).hexdigest()==manifest['weights'][k]
    prefix='imaged-turn/'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        hashes=[]
        for name,data in sorted(entries.items()):
            z.writestr(prefix+name,data)
            hashes.append(hashlib.sha256(data).hexdigest()+'  '+name+'\n')
        z.writestr(prefix+'SHA256SUMS',''.join(hashes))
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        for n,data in entries.items():assert z.read(prefix+n)==data
    print('Verified',len(entries),target,target.stat().st_size)
    return target
if __name__=='__main__':package('--test' in sys.argv)
