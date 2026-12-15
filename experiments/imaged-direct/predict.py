"""Run the one-pass transformer alone with a stack of preprocessed intensities."""
import argparse
from pathlib import Path
import torch
import numpy as np

from direct import load_model

def reconstruct(measured):
    """Input is [97,H,W] in split.json fit order, using the CNN's intensity units."""
    v=np.asarray(measured)
    if v.ndim!=3 or v.shape[0]!=97 or min(v.shape[1:])<6 or any(i%2 for i in v.shape[1:]):
        raise ValueError("Supply 97 exposures with even height and width, at least six pixels each.")
    if v.dtype.kind!='f' or not np.isfinite(v).all():
        raise ValueError('Expected finite floating point intensities.')
    x=torch.from_numpy(np.array(v,order='C',dtype=np.float32,copy=True))
    return load_model().predict(x.clamp_min(0)[None])[0].numpy()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stack',type=Path)
    parser.add_argument('output',type=Path,help='Output .npy file containing reconstructed amplitude')
    args=parser.parse_args()
    torch.set_num_threads(2)
    array=reconstruct(np.load(args.stack,allow_pickle=False))
    np.save(args.output,array)
    print('Wrote amplitude',array.shape,args.output)
