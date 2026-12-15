from pairs import *
import json
f=np.load(O/'frozen.npz')
t=np.load(O/'trained.npz')
assert np.array_equal(f['views'],t['views'])
assert np.array_equal(f['k'],t['k'])
def floats(z):return z.astype('d').round(8).tolist()
arrays=[f['target'],f['point'],f['alt'],t['point'],t['alt']]
k=f['k']
candidates=np.where(f['hot']&(f['views'].std((1,2))>1e-4))[0]
i=candidates[np.argmax(np.linalg.norm(k[0,candidates]-k[1,candidates],axis=1))]
data=dict(k=floats(k),frames=floats(f['views'].reshape(97,-1)),idx=int(i),
          models=[floats(v.reshape(2,-1)) for v in arrays])
payload=json.dumps(data,separators=(',',':'),allow_nan=False)
(O/'explore.html').write_text((D/'explorer.html.in').read_text().replace('__DATA__',payload))
