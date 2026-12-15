"""Small offline viewer. Pixels are quantized only after all reconstruction and scoring."""
from analyze import *
import zlib,base64
O=D/'out'
def compress(b):
    assert b.dtype==np.uint8
    return base64.b64encode(zlib.compress(b.tobytes(),level=5)).decode()
def frame(label,key):
    im=image(O,label,key)
    if label=='july':im=crop(im,rect)
    return compress(np.clip(np.rint(np.sqrt(im.clip(min=0))*127.5),0,255).astype('u1'))
truth=frame('nominal','ref')
charts=pd.read_csv(O/'charts.csv')
real=pd.read_csv(O/'july.csv').set_index('model')
K=np.load(P/'imaged-synthetic/kxy.npy')[:,:97].T
c=.15*1.12/(.525*2.7)
arrays=np.load(O/'test_setups.npy')
assert arrays.shape==(32,198)
def table(kind,seed,i=None):
    key=kind+('_'+str(seed) if seed else '')
    if kind=='july':
        scores=['One exposure']+[f"Rim {r.rim:.1f}%  ·  Bars {r.bf_strength:.3f}" for r in real.loc[MODELS].itertuples()]
        images=[frame(key,m) for m in ['ref']+MODELS]
        title='July  /  Real microscope'
        desc='The held-out July chart uses nominal illumination coordinates and frozen weights. The 32 reserved exposures stay out of inference.'
    else:
        stats=charts[charts.seed==seed].set_index('model').loc[MODELS]
        scores=['Original object']+[f"Rim {r.halo_percent:.1f}%  ·  Error {r.finest_intensity_rmse:.3f}" for r in stats.itertuples()]
        if not seed:
            images=[None]+[frame(key,m) for m in MODELS]
            title='Nominal  /  Synthetic control'
            desc='The microscope matches the original CNN and pixel transformer training setup.'
        else:
            with np.load(O/(key+'_display.npz')) as z:images=[None]+[compress(z[m]) for m in MODELS]
            if kind=='spiral':
                title=f"Spiral {i-23:02d}  /  New layout"
                desc='A new array follows a golden-angle spiral. No model trained on spiral layouts. The baseline slots were assigned by minimum total squared distance.'
            elif kind=='rotate':
                title=f"Setup {i+1:02d}  /  Rotated rings"
                desc='The simulated ring array was rotated, rescaled and perturbed. The fixed models receive their closest cyclic order within each ring.'
            else:
                title=f"Setup {i+1:02d}  /  Perturbed rings"
                desc='The simulated ring array was rescaled and perturbed. Each capture retains its nominal slot. The cutoff and lens aberrations vary by setup.'
    return dict(label=title,description=desc,radius=c if i is None else arrays[i,0],k=(K if i is None else arrays[i,4:].reshape(97,2)).round(6).tolist(),scores=scores,frames=images)
scenes=[table('july',0),table('nominal',0)]
for i,r in enumerate(charts[charts.seed!=0][['case','seed']].drop_duplicates().itertuples()):
    scenes.append(table(r.case,r.seed,i))
assert len(scenes)==34
with (O/'compare.html').open('w') as f:
    pre,post=(D/'compare.template').read_text().split('__DATA__')
    f.write(pre);json.dump(dict(truth=truth,scenes=scenes),f,separators=(',',':'),ensure_ascii=False);f.write(post)
