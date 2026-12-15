from PIL import Image
from pathlib import Path
for n in ('comparison','diagnostics','controls','profiles','calibration'):
    p=Path(n+'.png')
    if p.exists():
        im=Image.open(p)
        im.thumbnail((850,700))
        im.save('/tmp/rad/'+n+'.png')
