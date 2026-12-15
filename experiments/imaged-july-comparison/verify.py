"""Check document links, bar eligibility, image inventory and the frequency calculations."""
from pathlib import Path
from PIL import Image
import json,base64,io,re
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parent
T=R/'tables'
for p in R.glob('*.md'):
    for target in re.findall(r'\]\(([^)]+)\)',p.read_text()):
        assert target.startswith('https://') or (R/target).is_file(),target
for p in R.glob('*.png'):
    with Image.open(p) as im:im.verify()
html=(R/'viewer.html').read_text()
data=json.loads(html.split('const data=',1)[1].split(';\n',1)[0])
assert len(data)==30
for v in data.values():
    with Image.open(io.BytesIO(base64.b64decode(v['image']))) as im:
        assert im.size==(896,896)
        im.verify()
assert len(pd.read_csv(T/'flanks.csv').query('clear>=36'))==10
assert len(pd.read_csv(T/'period_summary.csv').query('step==1000 and fold==-1 and sigma==1.5 and length==36 and detected==10'))==2
p=pd.read_csv(T/'white_peaks.csv')
q=p.query("step=='change' and fold==-1 and axis=='all'")
assert sorted(q.frequency_bin)==[40,40,42,42]
spec=pd.read_csv(T/'bands.csv')
assert np.allclose(spec.groupby(['position','arm','metric']).fraction.sum(),1)
assert len(pd.read_csv(T/'gain_contributions.csv'))>0
assert json.loads((T/'audit.json').read_text())['complete']
print('Verified links, all 30 viewer images, figures, frequencies and signed band totals')
