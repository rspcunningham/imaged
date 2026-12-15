from figures import images
from common import *
from analyze import read
import zlib,base64
def compress(a):
    return base64.b64encode(zlib.compress(np.ascontiguousarray(a).tobytes(),5)).decode()
def chart(tag,label):
    ims=images(tag)
    if tag=='july':
        ref=read('july').set_index('model');scores=['One measurement']
        for key in ARMS:
            row=ref.loc[key];scores.append(f'Rim {row.rim:.1f}%   ·   Contrast {row.bf_strength:.3f}')
    else:
        seed=0 if tag=='nominal' else int(tag.split('_')[-1])
        t=read('charts');ref=t[t.seed==seed].set_index('model');scores=['Original object']
        for key in ARMS:
            row=ref.loc[key];scores.append(f'Rim {row.halo_percent:.1f}%   ·   Error {row.finest_intensity_rmse:.3f}')
    imgs=[]
    for key in ('ref',)+ARMS:
        z=ims[key]
        data=compress(np.rint(np.sqrt(z.clip(0,4))*127.5).astype('u1'))
        imgs.append([z.shape[1],z.shape[0],data])
    return dict(label=label,real=tag=='july',scores=scores,imgs=imgs)
bench=np.load(RES/'pair_images.npz')
data={k:bench[k] for k in bench.files}
t=read('pairs').set_index(['seed','model'])
with (RES/'compare.html').open('w') as f:
    start,end=(BASE/'viewer.in.html').read_text().split('__DATA__')
    f.write(start)
    pairs=[]
    for j in range(128):
        z=np.stack([data[k][j] for k in ('target',)+ARMS]).astype('<f4')
        assert z.shape==(5,2,48,48)
        scores=['True change 100%']
        for key in ARMS:
            row=t.loc[(100000+j,key)]
            scores.append(f"Recovered {row.projection/row.blind_mse:.3%}")
        pairs.append(dict(scores=scores,values=compress(z)))
    json.dump(dict(pairs=pairs,charts=[chart(*arg) for arg in [('july','July'),('aligned_592300','Rings 01'),('spiral_923900','Spiral 01'),('rotate_592312','Rotated 13'),('nominal','Nominal')]]),f,separators=(',',':'),ensure_ascii=False)
    f.write(end)
