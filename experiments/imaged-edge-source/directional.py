"""Does the mean training data loss favor increasing the bright part of the edge?"""
from pathlib import Path
import json,argparse
from zipfile import ZipFile
import numpy as np
import pandas as pd
from probe import array,STEPS
p=argparse.ArgumentParser()
p.add_argument('--source',type=Path,default=Path('../imaged-stopping-models.zip'))
p.add_argument('--cache',type=Path,required=True)
args=p.parse_args()
rows=[]
with ZipFile(args.source) as z:
    for f in range(4):
        m=json.loads(z.read(f'fold{f}/meta.json'))
        names=m['fit']
        target=np.sqrt((array(z,f,'observed.npy')[:97].astype(float)+.01).clip(min=0))
        for s in STEPS:
            with array(z,f,f'step{s:04}/fit.npz') as snap:
                g=snap['gains'].astype(float)
                b=snap['offsets'].astype(float)
                ref=snap['train_loss'].item()
            for amount in [-.1,0.,.1,.5,1.]:
                raw=np.load(args.cache/f'probes{f}'/f'{s}_{amount}.npy',mmap_mode='r')
                preds=np.sqrt(.01+b[:,None,None]+g[:,None,None]*raw[:97])
                losses=((preds-target)**2).mean(axis=(1,2))
                if amount==0:assert abs(np.mean(losses)/ref-1)<1e-5
                for name,err in zip(names,losses,strict=True):
                    rows.append(dict(fold=f,filename=name,step=s,removed=amount,ring=int(name[4:6]),mse=err))
d=pd.DataFrame(rows)
d.to_csv('tables/training_full.csv',index=False)
for k in (['step'],['step','ring']):
    q=d.groupby(k+['removed']).mse.mean().unstack()
    pct=100*(q.div(q[0.],axis=0)-1)
    print(pct.round(5).to_string())
