"""Index the union of pixels covered by the exact random training draws in a block."""
import numpy as np
from pathlib import Path

def group(draws,total):
    # Build the crop indices in scene order.
    z=draws.reshape(-1,3)
    order=np.argsort(z[:,0],kind='stable')
    ptr=np.r_[0,np.cumsum(np.bincount(z[:,0],minlength=total))]
    return z,order,ptr

def size_info(draws,n):
    z,order,ptr=group(draws,n)
    totalpix=np.zeros(n,np.int64)
    b=np.zeros((144,144),bool)
    for i in range(n):
        b.fill(False)
        for k in order[ptr[i]:ptr[i+1]]:
            _,y,x=z[k].tolist()
            b[y:y+28,x:x+28]=True
        totalpix[i]=b.sum()
    return z,order,ptr,np.r_[0,np.cumsum(totalpix)]
if __name__=='__main__':
    from fit import schedule
    draws=schedule(8192)
    for i,zz in enumerate(np.split(draws,4)):
        z,order,ptr,idx=size_info(zz,8192)
        print(i,idx[-1],(int(idx[-1])*97*2+len(z)*(2*64**2+4*28**2))/1e9,flush=True)
