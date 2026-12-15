from common import *
sys.path.insert(0,str(P/'imaged-stopping'))
import fit
torch.set_num_threads(1)
meta=json.loads((P/'imaged-july-comparison/inputs/fold0/meta.json').read_text())
assert meta['fit']==split['fit'] and meta['withhold']==split['withhold']
fit.TOP,fit.LEFT,fit.SIZE=76,396,360
study,held,scale=fit.data(Path('/tmp/iil/20260728-122052-usaf-g9'),meta)
assert np.array_equal(study.captures.numpy(),np.load(P/'imaged-july-whole/observations.npy'))
assert [str(c.filename) for c in held.capture_metadata]==split['withhold']
assert np.array_equal(kyx,np.load(P/'imaged-july-comparison/inputs/fold0/kxy.npy'))
assert np.array_equal(kyx[0,97:],held.illumination_kx.numpy())
assert np.array_equal(kyx[1,97:],held.illumination_ky.numpy())
np.save(D/'held_july.npy',held.captures.numpy())
print(scale,held.captures.shape,meta['train_scale']/meta['center_scale'])
