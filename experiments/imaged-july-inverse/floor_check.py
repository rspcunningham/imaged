"""Check using the July loss floor in place of flooring raw intensities at zero."""
from pathlib import Path
import sys, numpy as np, torch
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'imaged-inverse-demo'))
from reconstruct import load_model
torch.set_num_threads(1)
v=np.load(D.parent/'imaged-july-comparison/inputs/fold0/observed.npy',mmap_mode='r')[:97]
with torch.inference_mode():
    model=load_model()
    a=model(torch.from_numpy(v.clip(min=-.01))[None])[0].numpy()
    assert np.isfinite(a).all()
    np.savez(D/'floor_check.npz',object=a)
