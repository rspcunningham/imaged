"""Calibrate on support pixels and score on disjoint query pixels."""
import pandas as pd
from score import mask_codes,amplitude,calibrate
from target import *
import argparse
def main(state,fast=False):
    m=mask_codes()
    tests=[(m==k,(m>=0)&(m!=k)) for k in range(4)]
    assert all(s.sum()==2304 and q.sum()==6912 and not (s&q).any() for s,q in tests)
    meta=json.loads((HERE/'split.json').read_text())
    observed=np.load(HERE/'measurement.npz')['observed'][97:].astype(float)
    rows=[]
    for f in sorted(state.glob('*/pred*.npy')):
        arm=f.parent.name
        step=int(f.stem[4:])
        if fast and step not in [200,500,1000]:continue
        path=HERE/'fits'/arm/f'{step:04}.npz'
        if not path.exists():continue
        d=np.load(path)
        for j,(p,y,name) in enumerate(zip(np.load(f,mmap_mode='r'),observed,meta['withhold'],strict=True)):
            p=p.astype(float).clip(min=0)
            e=[]
            for s,q in tests:
                g,b=calibrate(p[s],y[s],True)
                e.append(np.mean((amplitude(p[q]*g+b)-amplitude(y[q]))**2))
            rows.append(dict(arm=arm,step=step,led=name,ring=int(name[4:6]),calibrated=np.mean(e),known=d['held'][j]))
    df=pd.DataFrame(rows)
    df.to_csv(HERE/'tables'/'test_by_led.csv',index=False)
    for idx,k in [(['arm','step','ring'],'test_by_ring'),(['arm','step'],'test')]:
        out=df.groupby(idx)[['calibrated','known']].mean()
        out.to_csv(HERE/'tables'/(k+'.csv'))
    print((out*1e6).round(4).to_string())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--state',type=Path,default=HERE/'states')
    p.add_argument('--fast',action='store_true')
    args=p.parse_args()
    main(args.state,args.fast)
