"""Compare separately optimized solutions under the same external pixel calibration as the rim edits."""
from pathlib import Path
from zipfile import ZipFile
import sys,argparse,json
import pandas as pd
import numpy as np
from scipy.ndimage import maximum_filter
from probe import array,queries
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'imaged-stopping'))
from score import amplitude,calibrate
a=argparse.ArgumentParser()
a.add_argument('--source',type=Path,default=Path('../imaged-stopping-models.zip'))
a.add_argument('--gains',type=Path,required=True)
a.add_argument('--work',type=Path,required=True)
a.add_argument('--bright',type=Path,required=True)
a.add_argument('--early',type=Path,required=True)
args=a.parse_args()
mask=np.zeros((224,224),bool)
for q in queries():mask[q]=True
support=~maximum_filter(mask,size=25,mode='constant',cval=True)
support[::2,:]=False
support[:,::2]=False
assert support.sum()==8682
rows=[]
with ZipFile(args.source) as z:
    for f in range(4):
        m=json.loads(z.read(f'fold{f}/meta.json'))
        obs=array(z,f,'observed.npy')[97:].astype(float)*(m['train_scale']/m['center_scale'])
        methods={name:root/f'fold{f}'/(name+'_pred.npy') for name,root in
                [('200',args.work),('500',args.work),('1000',args.work),('plain',args.work),('tv_0.0015',args.work),
                 ('bright_0.035_tv_0.0015',args.bright),('early',args.early)]}
        if f==0:
            for t in ['locked_0500','release_0500']:
                methods[t]=args.gains/'fold0'/t/'pred.npy'
        for label,path in methods.items():
            preds=np.load(path)
            for n,y,p in zip(m['withhold'],obs,preds,strict=True):
                p=p.astype(float).clip(min=0)
                g,b=calibrate(p[support],y[support],True)
                vals=[((amplitude(p[q]*g+b)-amplitude(y[q]))**2).mean() for q in queries()]
                rows.append(dict(method=label,fold=f,filename=n,ring=int(n[4:6]),mean=np.mean(vals),
                       edge0=vals[0],edge1=vals[1],edge2=vals[2]))
d=pd.DataFrame(rows)
ref=pd.read_csv('tables/probe.csv').query("part=='test' and removed==0")
orig=d[d.method.isin(['200','500','1000'])].copy()
orig['step']=orig.method.astype(int)
pairs=orig.merge(ref,on=['step','filename','fold'],validate='one_to_one')
np.testing.assert_allclose(pairs.mean_x,pairs.mean_y,rtol=1e-4)
d.to_csv('tables/refitted_edges.csv',index=False)
print((d.groupby('method',sort=False)['mean'].agg(['size','mean'])).to_string())
print((d.groupby(['method','fold'],sort=False)['mean'].mean().unstack()*1e3).round(5).to_string())
