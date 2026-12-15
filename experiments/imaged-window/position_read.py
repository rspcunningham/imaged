"""Read existing weights only. No inference or training."""
from settings import *
import torch,numpy as np
state=torch.load(D/'pixel/weights.pt',weights_only=True,map_location='cpu')
w=np.stack([state[f'blocks.{n}.bias'].numpy().reshape(8,7,7) for n in range(2)])
np.save(D/'position_table.npy',w)
