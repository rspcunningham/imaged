"""Trace the final support of explicit stripe stamps in the 8192 scored training crops."""
from pathlib import Path
import numpy as np, inspect, sys, json, hashlib, csv
from multiprocessing import get_context
p=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(p/'imaged-window'))
sys.path.insert(0,str(p/'imaged-mixed'))
import common, diversity
ref=list(csv.DictReader((p/'imaged-window/manifest.csv').open()))
pitch0=next(o["pitch"] for o in json.loads((p/'imaged-inverse-demo/chart.json').read_text())["bars"] if o["group"]==9 and o["element"]==3)
_,loc=common.batches()
# Track stamp provenance, leaving amplitude and phase untouched. Partially transparent
# pixels can have overlapping provenance. Ignore edge effects outside the stamped region.
orig=inspect.getsource(diversity.generate)
src=orig.replace('    phase=np.zeros_like(amp)','    phase=np.zeros_like(amp)\n    labels=np.zeros_like(amp,dtype=np.uint8)')
src=src.replace('        if kind==\'T\' and not phase_only:', '''        if not phase_only:
            prev=labels[win]
            prev[(alpha==1) if feather else inside]=0
            if kind=='G':
                marker=1
                if .8*pitch0<=pitch<=1.2*pitch0:marker|=2
                prev[(alpha>0) if feather else inside]|=marker
        if kind=='T' and not phase_only:''')
src=src.replace('return amp,phase','return amp,phase,labels')
env=dict(vars(diversity),pitch0=pitch0)
exec(src,env)
def trace(i):
    a,ph,labels=env['generate'](i)
    assert hashlib.sha256(a.tobytes()+ph.tobytes()).hexdigest()==ref[i]['sha256']
    counts=[]
    for r in range(4):
        y,x=loc[r,i]*4+24
        roi=np.s_[y:y+24,x:x+24]
        m=labels[roi]
        counts.append([i,r,int((m>0).sum()),int(((m&2)!=0).sum()),np.ptp(a[roi])])
    return counts
if __name__=='__main__':
    with get_context('fork').Pool(4) as pool: z=np.array(pool.map(trace,range(2048))).reshape(-1,5)
    print('pitch',pitch0,'+/-20%',[.8*pitch0,1.2*pitch0])
    print('Objects',len(np.unique(z[:,0])),'crops',len(z),'flat amplitude crops',np.sum(z[:,4]==0))
    for k in (2,3):
        print(['any explicit stamped stripe','matched pitch'][k-2], 'crops with any surviving pixels',np.sum(z[:,k]>0),'fraction',np.mean(z[:,k]>0),'over 10% of area',np.sum(z[:,k]>.1*576),'share of scored pixels',z[:,k].mean()/576)
    np.savetxt(p/'imaged-sampling-audit'/'crops.csv',z,fmt=['%d','%d','%d','%d','%.6f'],delimiter=',',comments='',header='scene,rep,stripe_pixels,close_pitch_pixels,amplitude_range')
