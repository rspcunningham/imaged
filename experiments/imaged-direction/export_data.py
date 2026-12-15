"""Publish the exact arrays passed to both predictions, with metadata kept separate."""
from pairs import *
import hashlib
def generate_benchmark():
    data=[pair(i,24) for i in range(100000,100128)]
    raw,k,t,s=zip(*data)
    target=np.stack(t)[:,:,24:-24,24:-24]
    f=O/'direction-128.npz'
    np.savez_compressed(f,intensity=np.stack(raw),kxy=np.stack(k),amplitude=target,
        seed=np.arange(100000,100128),cutoff=np.array([z['cutoff']/H for z in s]),
        background=np.stack([z['bg'] for z in s]),reference_k=np.stack([z['refs']/H for z in s]),
        detail_k=np.stack([z['high']/H for z in s]))
    q=np.load(f,allow_pickle=False)
    for key in q.files:print(key,q[key].shape,q[key].dtype)
    assert np.array_equal(q['intensity'],raw) and np.array_equal(q['kxy'],k)
    assert np.array_equal(q['amplitude'],target)
    fr=np.load(O/'frozen.npz')
    assert np.array_equal(fr['views'],raw[0]) and np.array_equal(fr['target'],target[0]) and np.array_equal(fr['k'],k[0])
    print(f, f.stat().st_size,hashlib.sha256(f.read_bytes()).hexdigest())
if __name__=='__main__':generate_benchmark()
