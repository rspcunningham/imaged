import zipfile,tempfile,subprocess,os,sys
from pathlib import Path
main=Path(__file__).resolve().parent.parent
test='--test' in sys.argv
with tempfile.TemporaryDirectory(prefix='turn-check-') as temp:
    d=Path(temp)
    for name in ['imaged-window','imaged-inverse-demo','imaged-july-factorial','imaged-july-whole','imaged-synthetic']:
        (d/name).symlink_to(main/'imaged/experiments'/name,target_is_directory=True)
    with zipfile.ZipFile(main/('turn-smoke.zip' if test else 'Imaged-rotated-pairs.zip')) as z:
        import hashlib
        for line in z.read('imaged-turn/SHA256SUMS').decode().splitlines():
            expected,n=line.split('  ',1)
            assert hashlib.sha256(z.read('imaged-turn/'+n)).hexdigest()==expected
        for n in z.namelist():
            if n.endswith(('.png','.log')) or n.endswith(('sweep.csv','fresh.csv','pairs.csv')) and not n.endswith('train_pairs.csv'):continue
            z.extract(n,d)
    here=d/'imaged-turn'
    def run(*args):subprocess.run(args,cwd=here,check=True)
    print('All archived files matched SHA256SUMS')
    run('bash','build.sh')
    train=os.environ.get('TP','python')
    run(train,'-c','from transfer import *;print(ch.P,ch.PRE); print(turn(setup_pair(320000),45)[0].shape);print(draw(320000,.4,24)[0].shape);print(optics("spiral",923900)[0].shape)')
    run('python','-c','from plots_turn import *;print(ALL,ARMS)')
    if not test:
        run(train,'-c','from evaluate import *;verify();print(list(load()))')
        run('python','-c','import turn_stats as s;s.checks()')
    print('Verified archive from a fresh copy.')
