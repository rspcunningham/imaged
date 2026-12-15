"""Stress test. Change only the image origins, undo the shift and retain the central region."""
from pathlib import Path
import torch, numpy as np
import direct,sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'imaged-inverse-demo'))
import reconstruct
torch.set_num_threads(3)
with torch.inference_mode():
    x=torch.from_numpy(np.load(D.parent/'imaged-july-whole/observations.npy')).clamp_min(0)[None]
    for k,func in [('transformer',direct.load_model().predict),('cnn',reconstruct.load_model())]:
        # All group 9.3 and edge scoring strips are inside this cutout.
        base=np.load(D/f'july_{k}.npy')
        blocks=[]
        for dy in range(8):
            for dx in range(8):
                z=func(torch.roll(x,(dy,dx),(2,3)))[0]
                z=torch.roll(z,(-4*dy,-4*dx),(0,1)).numpy()
                if dx==dy==0:assert np.max(abs(z-base))<2.e-5
                blocks.append(z[860:1340,220:732].copy())
        np.save(D/f'{k}.shifts.npy',np.stack(blocks))
        print(k,'done')
