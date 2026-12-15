"""Generate an offline linked comparison of the measured object arrays."""
import io,json,base64
from pathlib import Path
from PIL import Image
import pandas as pd
import numpy as np
from spatial import R,T,intensity
def build():
    metrics=pd.read_csv(T/'summary.csv')
    data={}
    for v in metrics.itertuples():
        if v.arm=='replay':continue
        arr=intensity(v.fold,v.arm,v.step)
        buffer=io.BytesIO()
        Image.fromarray(np.rint(np.clip(arr/2,0,1)*255).astype('uint8')).save(buffer,format='PNG',compress_level=2)
        data[f'{v.fold}-{v.step}-{v.arm}']=dict(halo=round(100*v.halo,1),held=round(v.held*1000,5),
            g9=round(v.g9_outer*1000,5),image=base64.b64encode(buffer.getvalue()).decode('ascii'))
    assert len(data)==30
    flanks=pd.read_csv(T/'flanks.csv').query('clear>=36')[['lo','hi','boundary','flank','axis','side']].to_dict('records')
    html=(R/'viewer.in.html').read_text().replace('__DATA__',json.dumps(data,separators=(',',':'))).replace('__LINES__',json.dumps(flanks))
    (R/'viewer.html').write_text(html)
if __name__=='__main__':build()
