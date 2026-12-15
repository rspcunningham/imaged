from pathlib import Path
import numpy as np,json
D=Path(__file__).resolve().parent
J=D.parent/'imaged-july-comparison'
def info(k):
    r=J/'inputs'/f'fold{k}'
    meta=json.loads((r/'meta.json').read_text())
    names=meta['fit']+meta['withhold']
    radii=np.linalg.norm(np.load(r/'kxy.npy').astype(float),axis=0)*.525*2.7/1.12
    return names,np.array([int(f[4:6]) for f in names]),radii
def geometry():
    control={}
    for k in range(4):
        names,ring,sin=info(k)
        assert set(ring)=={0,1,2,4,5,6}
        geom=(1-sin[:97]**2)**2
        control[k]={j:np.exp(np.log(geom[ring[:97]==j]).mean()-np.log(geom[:16]).mean()) for j in (4,5,6)}
    (D/'inputs'/'geometry.json').write_text(json.dumps(control,indent=2))
    print(control[0])
if __name__=='__main__':geometry()
