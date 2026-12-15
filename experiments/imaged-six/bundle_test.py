"""Local packaging check using the clean experimental checkout."""
from pathlib import Path
import zipfile,tempfile,subprocess,os,sys
root=Path(__file__).resolve().parent.parent
target=root/('imaged-six-preflight.zip' if '--test' in sys.argv else 'Imaged-six-replay.zip')
with tempfile.TemporaryDirectory(prefix='imaged-six-verify-') as tmp:
    d=Path(tmp)
    for n in ('imaged-window','imaged-july-whole','imaged-synthetic','imaged-inverse-demo','imaged-july-factorial'):
        (d/n).symlink_to(root/'imaged/experiments'/n,target_is_directory=True)
    with zipfile.ZipFile(target) as z:z.extractall(d)
    path=d/'imaged-six'
    python=os.environ.get('TP','python')
    def run(*args):subprocess.run(args,cwd=path,check=True)
    run('sha256sum','--quiet','-c','SHA256SUMS')
    run('bash','build.sh')
    run(python,'preflight.py')
    if '--test' not in sys.argv:
        run(python,'-c',"from tests import load;print('Weights read from archive',list(load()))")
    run('python','-c',"from figures import read; print('Figure imports passed')")
