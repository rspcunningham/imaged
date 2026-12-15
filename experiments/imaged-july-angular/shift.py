"""Isolated crop-local tilt intervention on frozen fields. Uses the in-crop offsets from rings 1 and 2."""
from pathlib import Path
import numpy as np,json,sys,torch
from replay import D,J,R,FPMForwardModel, SpectralWindow,raw_pred
@torch.no_grad()
def main(path):
    folder=J/'inputs/fold0'
    m=json.loads((folder/'meta.json').read_text());names=m['fit']+m['withhold']
    ids=[names.index(f'imG-04-{k:02}.npy') for k in range(24)]
    kx,ky=map(torch.from_numpy,np.load(folder/'kxy.npy'))
    fw=FPMForwardModel(SpectralWindow(896,224,46),kx[ids]/4,ky[ids]/4)
    out=dict(training=np.array(ids)<97,y=np.load(folder/'observed.npy')[ids])
    tif=np.genfromtxt(D/'tables/crop_arcs.csv',delimiter=',',names=True,dtype=None,encoding=None)
    pick=tif[(tif['ring']==2)&(tif['model']=='observed')][0]
    x,y=pick['dx'],pick['dy']
    axis=(torch.arange(896,dtype=torch.float64)-447.5)/896
    phase=2*torch.pi*(axis[None,:]*x+axis[:,None]*y)
    pick=tif[(tif['ring']==1)&(tif['model']=='observed')][0]
    alt=2*torch.pi*(axis[None,:]*pick['dx']+axis[:,None]*pick['dy'])
    for tag,src in [('geometry',R/'fits/geometry/fold0/1000.npz'),('original',J/'results/fold0/SN/1000.npz')]:
        d=np.load(src)
        z,p=[torch.from_numpy(d[s])[None] for s in ['object','pupil']]
        norm=np.exp(np.mean(np.log(d['gains'][:16].astype(float))))
        for ramp,label in [(0*phase,'fixed'),(phase,'measured'),(alt,'ring1'),(-phase,'reverse')]:
            obj=z*torch.exp(1j*ramp).to(torch.complex64)
            pred=raw_pred(fw,obj,p)[0].numpy()*norm
            out[tag+'_'+label]=pred
    np.savez(path/'shifts.npz',**out)
if __name__=='__main__':main(Path(sys.argv[1]))
