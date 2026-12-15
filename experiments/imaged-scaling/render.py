"""Same noiseless forward operator used to simulate the CNN training views."""
from pathlib import Path
import sys, json
import numpy as np
import torch
P = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P/'imaged-july-factorial/vendor/src'))
from imaged.core.model import PtychographyModel
from imaged.core.pupil import pupil_cutoff_cyc_per_px_from_optics
torch.set_num_threads(1)
kx,ky=map(torch.from_numpy,np.load(P/'imaged-synthetic/kxy.npy'))
rings=[int(n[4:6]) for n in json.loads((P/'imaged-inverse-demo/split.json').read_text())['fit']]
assert 3 not in rings and len(rings)==97
offset=torch.tensor([.03 if r<=2 else {4:.004,5:.002,6:.0013}[r] for r in rings])[:,None,None]
model=PtychographyModel(torch.ones((1,97,144,144))*.3,kx[:97],ky[:97],object_to_capture_ratio=4,
    pupil_cutoff_cyc_per_px_init=pupil_cutoff_cyc_per_px_from_optics(.15,525e-9,1.12e-6,2.7,4),
    pupil_phase_radial_order=3,pupil_amplitude_radial_order=0)
fw=model.forward_model
pu=model.pupil().detach()
def render(x,ph):
    return fw.capture_intensity(fw.windowed_spectra((x*ph)[None],slice(None))*pu[:,None])[0]+offset
