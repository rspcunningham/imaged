"""Test for amplitude compression and changes in relative radiometric scale."""
from geometry import *
import csv
EDGES=[(484,544,225),(605,669,593),(243,290,588)]
mask=np.zeros((896,896),dtype=bool)
for a,b,c in EDGES:mask[c:c+14,a:b]=True
def write():
    out=[]
    for arm in ['SN','paired','geometry','rigid']:
        for k in range(4):
            for n in [200,500,1000]:
                path=J/'results'/f'fold{k}'/'SN' if arm=='SN' else D/'fits'/arm/f'fold{k}'
                f=path/f'{n:04d}.npz'
                if not f.exists():continue
                with np.load(f) as st:
                    z=abs(st['object'].astype(complex))
                    g=st['gains'];p=st['pupil']
                    w=(z[648:832,416:596]**2).mean()
                    mean=np.mean(g[:16]);globalgm=np.exp(np.log(g).mean())
                    high=np.stack([(z[y:y+14,a:b]**2).mean(1) for a,b,y in EDGES]).max(1)
                    vals=z[mask]
                    # Measure also simple mean excess over blank in raw, unconventionally scaled units.
                    out.append(dict(arm=arm,fold=k,step=n,white=w,cap=1/w-1,raw_peak=high.mean(),
                        raw_excess=high.mean()-w,normalized_peak=high.mean()/w-1,
                        rim_gt95=np.mean(vals>.95),rim_gt99=np.mean(vals>.99),rim_gt999=np.mean(vals>.999),
                        rim_max=vals.max(),global_gt95=np.mean(z>.95),global_gt99=np.mean(z>.99),
                        global_avg_g=globalgm,bf_mean=mean,bf_med=np.median(g[:16]),max_gain=g.max(),min_gain=g.min(),
                        pupil_dc=abs(p[0,0]),transmission=w*abs(p[0,0])**2*mean))
    with (D/'tables'/'ceiling.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(out[0]));writer.writeheader();writer.writerows(out)
    for d in out:
        if d['step']>=500:print(d['arm'],d['fold'],d['step'],*(round(float(d[k]),4) for k in ['white','raw_peak','normalized_peak','rim_gt95','rim_gt99','rim_max','bf_mean','pupil_dc','transmission']))
if __name__=='__main__':write()
